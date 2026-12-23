import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from gs_pipeline import optimization as opt_util
from gs_pipeline.dataset import read_point_cloud, prepare_dataset, capture_views, half_fov_horizontal
from gs_pipeline.evaluation import compression_ratio, evaluate, gaussian_count, point_count, gaussian_bytes
from gs_pipeline.gs_runner import (train_gaussians, prune_gaussians, add_gaussians, clean_iteration,
                                  backup_iteration, restore_iteration)
from gs_pipeline.quality import measure, stalled, print_round, print_summary, gt_score
from gs_pipeline.timing import StageTimer
from gs_pipeline import viz


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("las_file")
    parser.add_argument("--work_root", default=".", help="Root for generated data (<root>/<name>) and models (<root>/output/<name>).")
    parser.add_argument("--regenerate", action="store_true", help="Rebuild the base dataset even if it exists.", default=False)
    parser.add_argument("--eval_dir", help="folder with eval.json + GT images/masks, default data/<name>_eval")
    parser.add_argument("--error_metric", choices=["psnr", "ssim", "lpips"], default="psnr")
    parser.add_argument("--max_loops", type=int, default=10, help="Upper limit for loop rounds.")
    parser.add_argument("--compression_ratio", type=float, default=1, help="Target compression ratio r*.")
    parser.add_argument("--ratio_tol", type=float, default=0.01, help="r may be this much below r*.")
    parser.add_argument("--sh_degree", type=int, choices=[0, 1, 2, 3], default=3,
                    help="Max SH degree of the Gaussians.")
    parser.add_argument("--layer_masks", choices=["sam"], default=None,
                        help="Mask every DSORAC depth layer of every captured view (SAM2, sam2 conda env) "
                             "before compositing. Default: no masks.")
    # Ablation switches (run_experiments.py --ablation). Off by default, so normal runs are unchanged.
    parser.add_argument("--no_new_views", action="store_true", help="Ablation: do not capture new views in the loop.")
    parser.add_argument("--no_new_points", action="store_true", help="Ablation: do not add new Gaussians in the loop.")
    parser.add_argument("--tag", default="", help="Suffix for the output folder, e.g. _v1p0s1.")
    parser.add_argument("--data_dir", help="Work copy of the dataset for this run, default <base dataset>_work. "
                                           "Separate work copies let several runs of one model run at the same time.")
    # Off by default: it selects the checkpoint on the GT test views, i.e. model selection on the test set
    parser.add_argument("--keep_rule", action="store_true",
                        help="Return the previous checkpoint when a loop makes the GT metric worse (uses GT test views).")
    # Baseline for the loop: prune once to the target count, train, evaluate, no loop.
    parser.add_argument("--one_shot", action="store_true",
                        help="Baseline: one pruning step to the target count, then one training run, no loop.")
    parser.add_argument("--one_shot_iterations", type=int, default=3_000,
                        help="With --one_shot: training iterations after the pruning step (default: one loop round).")
    # Off by default: only extra copies into <model>/viz, the run itself is unchanged
    parser.add_argument("--save_viz", action="store_true",
                        help="Save snapshots of every stage into <model>/viz for scripts/make_pipeline_video.py.")

    args = parser.parse_args()
    if args.save_viz and args.one_shot:
        parser.error("--save_viz is only supported for the loop, not with --one_shot")
    half_h = half_fov_horizontal()

    gs_bytes = gaussian_bytes(args.sh_degree)

    name = Path(args.las_file).stem
    # SAM-masked base dataset in its own folder, so switching masks on/off never regenerates the other one
    base_dir = str(Path(args.work_root, name + ("_sam" if args.layer_masks else "")))
    data_dir = args.data_dir or f"{base_dir}_work"
    model_path = str(Path(args.work_root, "output",
                          f"{name}_sh{args.sh_degree}_cr{int(args.compression_ratio)}{args.tag}"))
    timer = StageTimer(Path(model_path, "timings.json"))

    with timer.stage("read_point_cloud"):
        xyz, rgb, bb_min, bb_max, normals = read_point_cloud(args.las_file)

    # Fail before training, not in the first optimize step: optimize() scales DBSCAN eps and
    # the coverage test by the point spacing, so a degenerate cloud would crash there.
    with timer.stage("check_spacing"):
        spacing = opt_util.estimate_spacing(xyz)
        print(f"point spacing {spacing:.4f}", flush=True)
        if not spacing > 0:
            raise ValueError(f"point spacing is {spacing} for {args.las_file}")

    sampling_rate = gs_bytes / 8 * args.compression_ratio

    with timer.stage("prepare_dataset", regenerate=args.regenerate):
        prepare_dataset(args.las_file, base_dir, data_dir, half_h, xyz, rgb, bb_min, bb_max, sampling_rate, args.regenerate,
                        layer_masks=args.layer_masks)

    checkpoint = 17_000
    viz_dir = Path(model_path, "viz") if args.save_viz else None
    viz_iterations = viz.VIZ_TRAIN_ITERATIONS if args.save_viz else []
    with timer.stage("train_initial", iterations=checkpoint):
        train_gaussians(model_path, data_dir, checkpoint, iterations=[*viz_iterations, checkpoint],
                        sh_degree=args.sh_degree)
    if viz_dir is not None:
        viz.save_initial(viz_dir, model_path, viz_iterations)
        # the video shows which parts of the loop were on (--no_new_views / --no_new_points / --layer_masks)
        (viz_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2))

    np.save(Path(model_path, "points.npy"), xyz)
    np.save(Path(model_path, "colors.npy"), rgb.astype(np.float32))
    if normals is not None:
        np.save(Path(model_path, "normals.npy"), normals)

    # evaluate against ground truth
    eval_dir = Path(args.eval_dir or Path(args.work_root, f"{name}_eval"))
    has_gt = (eval_dir / "eval.json").exists()
    gt_last = None   # GT metrics of the current checkpoint
    if has_gt:
        with timer.stage("evaluate_gt", checkpoint=checkpoint):
            gt_last = evaluate(model_path, args.las_file, eval_dir, args.sh_degree)

    n_points = point_count(args.las_file)
    n_target = int(n_points * 8 / (gs_bytes * args.compression_ratio))

    if args.one_shot:
        # Same thresholds as the first loop prune, plus random removal down to n_target, in one step
        with timer.stage("prune", loop=0, phase="one_shot"):
            prune_gaussians(checkpoint, model_path, (0.05, 3), 0.2, n_target)
        end = checkpoint + args.one_shot_iterations
        with timer.stage("train", loop=0, start=checkpoint, end=end):
            train_gaussians(model_path, data_dir, -1, f"{model_path}/chkpnt{checkpoint}.pth", [end],
                            sh_degree=args.sh_degree)
        clean_iteration(model_path, checkpoint)   # evaluate() and compression_ratio() read the latest PLY
        r = compression_ratio(args.las_file, model_path, args.sh_degree)
        gt = None
        if has_gt:
            with timer.stage("evaluate_gt", loop=0, checkpoint=end):
                gt = evaluate(model_path, args.las_file, eval_dir, args.sh_degree)
        # Own summary: print_summary needs a non-empty loop history
        Path(model_path, "loop_summary.json").write_text(json.dumps(
            {"reason": "one_shot", "r_star": args.compression_ratio, "r": r, "N": gaussian_count(model_path),
             "final_iteration": end, "gt_initial": gt_last["mean"] if gt_last else None,
             "gt": gt["mean"] if gt else None}, indent=2))
        print(f"one shot: N={gaussian_count(model_path)}  r={r:.3f}  "
              f"GT={gt['mean'] if gt else None}", flush=True)
        for f in ["points.npy", "colors.npy", "normals.npy", *Path(model_path).glob("events.out.tfevents.*")]:
            Path(model_path, f).unlink(missing_ok=True)
        timer.save()
        timer.print_summary()
        return

    n_base = len(list(Path(data_dir, "images").glob("*.png")))   # before any capture_views
    base_names = [f"{i:05d}" for i in range(n_base)]

    r_low = args.compression_ratio * (1 - args.ratio_tol)
    history = []
    reason = "Max iterations reached"
    size_factor = (0.05, 3)
    min_opacity = 0.2
    add_frac = 0.1
    new_factor = 0.1
    n_views = 20
    summary_path = Path(model_path, "loop_summary.json")
    for loop in range(args.max_loops):
        loop_start = time.perf_counter()
        r = compression_ratio(args.las_file, model_path, args.sh_degree)
        with timer.stage("measure", loop=loop, checkpoint=checkpoint):
            q, p10, _, method_dir = measure(model_path, checkpoint, data_dir, args.error_metric, names=base_names, save_maps=True)
        N = gaussian_count(model_path)

        r_ok = r >= r_low
        phase = "improve" if r_ok else "compress"
        history.append({"loop": loop, "checkpoint": checkpoint, "phase": phase,
                    "N": N, "r": r, "q": q, "p10": p10, "min_opacity": min_opacity})
        if gt_last is not None:
            history[-1]["gt"] = gt_last["mean"]
        print_round(history[-1], args.error_metric)

        round_dir = None
        if viz_dir is not None:
            round_dir = viz_dir / f"round_{loop}"
            viz.snapshot_ply(model_path, checkpoint, round_dir / "trained.ply")
            viz.save_error_view(round_dir, model_path, method_dir, data_dir, args.error_metric, base_names)

        # If this checkpoint already meets the compression target, it is a valid result: keep an untouched copy,
        # so it can be returned when the next loop makes the GT metric worse.
        # Only with --keep_rule; keep_previous also gates the restore after training below.
        keep_previous = args.keep_rule and has_gt and r_ok
        if keep_previous:
            backup_iteration(model_path, checkpoint)

        with timer.stage("prune", loop=loop, phase=phase):
            if phase == "compress":
                if loop >= 2:
                    prune_gaussians(checkpoint, model_path, size_factor, min_opacity, n_target, loop)
                else:
                    prune_gaussians(checkpoint, model_path, size_factor, min_opacity)
                size_factor = (size_factor[0] * 1.2 if size_factor[0] < 0.1 else 0.1, size_factor[1])
                min_opacity = min_opacity * 1.3 if min_opacity < 0.49 else 0.5
                count = gaussian_count(model_path)
                n_removed = N - count
                add_frac = new_factor * n_removed / count
                new_factor = new_factor - 0.03 if new_factor > 0 else 0
                new_factor = max(new_factor - 0.03, 0)
                n_views = 10
            else:
                prune_gaussians(checkpoint, model_path, (0.02, 4), 0.15)
                count = gaussian_count(model_path)
                n_removed = N - count
                add_frac = n_removed / count
                n_views = 30

        history[-1].update(n_after_prune=count, budget_frac=float(add_frac), n_views=n_views)
        if round_dir is not None:
            viz.snapshot_ply(model_path, checkpoint, round_dir / "pruned.ply")

        ply_path = Path(model_path, "point_cloud", f"iteration_{checkpoint}", "point_cloud.ply")
        with timer.stage("optimize", loop=loop):
            new_poses, picked = opt_util.optimize(model_path, method_dir, ply_path,
                                                  args.error_metric, budget_frac=add_frac, n_views=n_views,
                                                  stride=2, seed=loop, radius_ratio=0.05, viz_dir=round_dir)

        shutil.rmtree(method_dir / args.error_metric, ignore_errors=True)
        shutil.copy(method_dir / "scores.json", Path(model_path, f"scores_loop{loop}.json"))
        shutil.rmtree(method_dir, ignore_errors=True)

        indices_path = Path(model_path, f"add_idx_loop{loop}.npy")
        np.save(indices_path, picked)
        if not args.no_new_points:
            with timer.stage("add_gaussians", loop=loop, n_added=int(len(picked))):
                add_gaussians(checkpoint, model_path, indices_path)
            if round_dir is not None:
                viz.snapshot_ply(model_path, checkpoint, round_dir / "added.ply")

        if new_poses and not args.no_new_views:
            with timer.stage("capture_views", loop=loop, n_views=len(new_poses)):
                capture_views(args.las_file, data_dir, new_poses, "POINTS", layer_masks=args.layer_masks)

        with timer.stage("train", loop=loop, start=checkpoint, end=checkpoint + 3_000):
            train_gaussians(model_path, data_dir, checkpoint + 3_000,
                            f"{model_path}/chkpnt{checkpoint}.pth", [checkpoint + 3_000], sh_degree=args.sh_degree)
        clean_iteration(model_path, checkpoint)
        prev_checkpoint, checkpoint = checkpoint, checkpoint + 3_000

        went_back = False
        if has_gt:
            with timer.stage("evaluate_gt", loop=loop, checkpoint=checkpoint):
                gt_new = evaluate(model_path, args.las_file, eval_dir, args.sh_degree)
            # Both checkpoints meet the compression target and the new one is worse on GT -> keep the previous one
            if keep_previous and compression_ratio(args.las_file, model_path, args.sh_degree) >= r_low \
                    and gt_score(gt_new, args.error_metric) < gt_score(gt_last, args.error_metric):
                restore_iteration(model_path, prev_checkpoint, checkpoint)
                history[-1]["rejected"] = {"checkpoint": checkpoint, "gt": gt_new["mean"]}
                key = args.error_metric.upper()
                reason = (f"GT {key} dropped {gt_last['mean'][key]:.4f} -> {gt_new['mean'][key]:.4f} at iteration "
                          f"{checkpoint}, kept iteration {prev_checkpoint}")
                print(f"[keep] {reason}", flush=True)
                checkpoint = prev_checkpoint
                went_back = True
            else:
                gt_last = gt_new

        history[-1]["seconds"] = round(time.perf_counter() - loop_start, 2)
        print(f"[time] loop {loop}: {history[-1]['seconds']:.1f}s", flush=True)
        summary_path.write_text(json.dumps({"history": history}, indent=2))

        if went_back:
            break
        if stalled(history):
            reason = f"No progression - quality converged {phase}"
            break
        if loop == args.max_loops - 1:
            reason = f"Max iteration reached - achieved compression {r}"
            break

    if viz_dir is not None:
        viz.snapshot_ply(model_path, checkpoint, viz_dir / "final.ply")
    Path(model_path, f"chkpnt{checkpoint}.pth").unlink(missing_ok=True)
    shutil.rmtree(Path(model_path, "previous_model"), ignore_errors=True)
    for f in ["points.npy", "colors.npy", "normals.npy", *Path(model_path).glob("add_idx_loop*.npy"),
                *Path(model_path).glob("events.out.tfevents.*")]:
        Path(model_path, f).unlink(missing_ok=True)
    print_summary(history, reason, args.compression_ratio, r_low, args.error_metric, summary_path)
    timer.save()
    timer.print_summary()

if __name__ == "__main__":
    main()
