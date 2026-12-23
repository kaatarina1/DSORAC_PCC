"""Hierarchical level of detail (LOD) Gaussians from a point cloud.

Level 0 is a normal 3DGS model trained on a far (hemi)sphere of cameras from a sparse point sample. Every next
level starts from the previous one: its cameras are closer, cut(k) is rendered at them, the error is projected
to the denser point sample of the new level, and the Gaussians that own the worst points are refined into
children at those points. Only the new children are trained (no densification), so coarser levels keep what
they learnt from farther away. The last level uses the quadrant hemispheres of the compression pipeline (only
the ones with the highest error) and gets one improvement round: error-driven points from the full cloud and
close-up views, as in pipeline.py. A blend-aware fine-tune of the whole tree finishes it. See
gs_pipeline/lod.py for the camera / sampling schedule and gaussian_splatting_utils/lod_tree.py for the format.

python lod_pipeline.py data/pc/bezigrad_normals.las
python lod_pipeline.py data/pc/bezigrad_normals.las --far_levels 2 --radius_factor 2 --final_sampling 4

Outputs in <work_root>/output/<name>_lod_sh<d>/:
  lod_state.pth                         the tree (all levels), read by render_views.py --lod, lod_viewer.py, lod_eval.py
  point_cloud/iteration_<n>/point_cloud.ply + lod.npz   all Gaussians in the 3DGS layout + the tree arrays
  lod.json                              levels, radii, counts, quality per level, scene target / radius
  levels/state_<k>.pth                  state after each level (a rerun continues from the last one, --restart redoes all)
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from gs_pipeline import dataset, lod
from gs_pipeline.dataset import read_point_cloud, half_fov_horizontal, scene_layout, capture_sphere, capture_views
from gs_pipeline.evaluation import evaluate
from gs_pipeline.gs_runner import train_gaussians
from gs_pipeline.timing import StageTimer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("las_file")
    p.add_argument("--work_root", default=".")
    p.add_argument("--regenerate", action="store_true", help="recapture every level dataset")
    p.add_argument("--restart", action="store_true", help="ignore the saved level states and train everything again")
    p.add_argument("--eval_dir", help="folder with eval.json + GT, default <work_root>/<name>_eval")
    p.add_argument("--sh_degree", type=int, choices=[0, 1, 2, 3], default=3)
    p.add_argument("--layer_masks", choices=["sam"], default=None,
                   help="mask every DSORAC depth layer of every captured view (SAM2, sam2 conda env); "
                        "datasets and model get the suffix _sam")
    # camera / sampling schedule
    p.add_argument("--far_levels", type=int, default=2, help="levels farther than the main hemisphere")
    p.add_argument("--h", type=float, help="main hemisphere radius instead of the one fitted to the scene "
                                           "(subtiles of a tile share it, so their trees can be merged)")
    p.add_argument("--final_radius", type=float, help="radius of the final level instead of the mean quadrant radius")
    p.add_argument("--terrain", action="store_true", help="always hemisphere + quadrants, never a full sphere")
    p.add_argument("--radius_factor", type=float, default=2.0, help="camera radius ratio between neighbouring levels")
    p.add_argument("--final_sampling", type=int, default=4, help="every n-th point is in the final level's sample")
    p.add_argument("--sampling_factor", type=int, default=4, help="sample gets this much sparser per level up")
    p.add_argument("--far_cams", type=int, default=120)
    p.add_argument("--cams", type=int, default=200, help="per hemisphere at radius h and per quadrant (object scenes: x1.25)")
    p.add_argument("--quadrant_mass", type=float, default=0.75, help="capture quadrants holding this share of the error")
    p.add_argument("--final_views", type=int, default=30, help="error-driven close-up views (object scenes, improvement)")
    # refinement / training
    p.add_argument("--refine_frac", type=float, default=0.5, help="share of eligible Gaussians refined per level")
    p.add_argument("--add_frac", type=float, default=0.1, help="improvement round: added points / Gaussians")
    p.add_argument("--no_improve", action="store_true", help="skip the improvement round of the final level")
    p.add_argument("--iters0", type=int, default=10_000)
    p.add_argument("--level_iters", type=int, default=5_000)
    p.add_argument("--final_iters", type=int, default=7_000)
    p.add_argument("--improve_iters", type=int, default=3_000)
    p.add_argument("--blend_iters", type=int, default=4_000)
    args = p.parse_args()

    name = Path(args.las_file).stem + ("_sam" if args.layer_masks else "")
    dataset.LAYER_MASKS = args.layer_masks
    data_root = Path(args.work_root, f"{name}_lod")
    model_path = Path(args.work_root, "output", f"{name}_lod_sh{args.sh_degree}")
    levels_dir = model_path / "levels"
    levels_dir.mkdir(parents=True, exist_ok=True)
    timer = StageTimer(model_path / "timings.json")
    if args.restart:
        for f in levels_dir.glob("state_*.pth"):
            f.unlink()

    with timer.stage("read_point_cloud"):
        xyz, rgb, bb_min, bb_max, normals = read_point_cloud(args.las_file)
        layout = scene_layout(xyz, bb_min, bb_max, half_fov_horizontal(), force_terrain=args.terrain)
        if args.h:
            layout["h"] = float(args.h)
    np.save(model_path / "points.npy", xyz)
    np.save(model_path / "colors.npy", rgb.astype(np.float32))
    if normals is not None:
        np.save(model_path / "normals.npy", normals)

    m = args.far_levels
    final = m + 1
    radii = lod.level_radii(layout["h"], m, args.radius_factor)
    sampling = lod.level_sampling(m, args.final_sampling, args.sampling_factor)
    main_cams = int(args.cams * 1.25) if layout["full_sphere"] else args.cams
    data = [data_root / f"level_{k}" for k in range(final + 1)]
    state = [levels_dir / f"state_{k}.pth" for k in range(final + 1)]
    info = {"layout": lod.to_jsonable({k: v for k, v in layout.items() if k != "quadrants"}),
            "radii": list(radii), "sampling": sampling, "levels": []}
    print(f"radii {[round(r, 2) for r in radii]} + final, sampling {sampling}, "
          f"{'object (full sphere)' if layout['full_sphere'] else 'terrain (hemisphere + quadrants)'}")

    def pool(k):
        path = levels_dir / f"pool_{k}.npy"
        np.save(path, np.arange(0, len(xyz), sampling[k]))
        return path

    def measure_error(state_path, cut, source, tag, k_pool):
        meas = levels_dir / f"measure_{tag}"
        with timer.stage("measure", tag=tag, cut=cut):
            lod.lod_measure(state_path, source, meas, cut)
        idx = np.load(pool(k_pool))
        with timer.stage("point_error", tag=tag):
            E = lod.point_error(xyz[idx], None if normals is None else normals[idx], meas)
        err_path = levels_dir / f"error_{tag}.npy"
        np.save(err_path, E)
        return meas, err_path, E

    def level_done(k, quality=None):
        entry = {"level": k, "radius": radii[k] if k < len(radii) else None}
        if quality is not None:
            entry["psnr_own_views"] = quality
        info["levels"].append(entry)

    # ---- far levels + main hemisphere: captures
    for k in range(m + 1):
        with timer.stage("capture", level=k):
            lod.capture_level(args.las_file, data[k], layout, radii[k], args.far_cams if k < m else main_cams,
                              sampling[k], args.regenerate)

    # ---- level 0: ordinary 3DGS on the farthest cameras from the sparsest sample
    if not state[0].exists():
        m0 = levels_dir / "level_0_model"
        with timer.stage("train_level", level=0, iterations=args.iters0):
            train_gaussians(str(m0), str(data[0]), args.iters0, iterations=[args.iters0], sh_degree=args.sh_degree)
        lod.lod_init(m0 / f"chkpnt{args.iters0}.pth", state[0], radii[0])
    level_done(0)

    # ---- levels 1 .. m: refine where cut(k-1) is worst at the closer cameras of level k
    for k in range(1, m + 1):
        if not state[k].exists():
            _, err, _ = measure_error(state[k - 1], k - 1, data[k], f"{k - 1}_at_{k}", k)
            with timer.stage("refine", level=k):
                lod.lod_refine(state[k - 1], state[k], k - 1, k, radii[k], model_path, pool(k), error=err,
                               refine_frac=args.refine_frac)
            with timer.stage("train_level", level=k, iterations=args.level_iters):
                lod.lod_train(state[k], state[k], [data[k]], [k], levels_dir / "scratch", "cut", args.level_iters, level=k)
        level_done(k)

    # ---- final level: where is level m worst? -> which quadrants / close-up views to capture
    if not state[final].exists():
        meas, _, E_m = measure_error(state[m], m, data[m], f"{m}_own", final)
        info["levels"][m]["psnr_own_views"] = lod.mean_quality(meas)
        idx = np.load(pool(final))
        if layout["quadrants"]:
            chosen = lod.select_quadrants(layout, xyz[idx], E_m, args.quadrant_mass)
            r_final = float(np.mean([q["radius"] for q in chosen]))
            params = {"lasFile": str(Path(args.las_file).resolve()), "quadrants": chosen, "cams": args.cams,
                      "sampling": sampling[final]}

            def capture_final():
                for q in chosen:
                    capture_sphere(args.las_file, data[final], q["target"], q["radius"], args.cams, False,
                                       q["ratio"], sampling[final])
            with timer.stage("capture", level=final, quadrants=len(chosen)):
                lod.cached_capture(data[final], params, capture_final, args.regenerate)
        else:
            with timer.stage("final_views"):
                poses, _ = lod.final_views(model_path, meas, args.final_views)
            r_final = float(np.median([np.linalg.norm(np.subtract(e, t)) for e, t, _ in poses]))
            with timer.stage("capture", level=final, views=len(poses)):
                lod.capture_poses(args.las_file, data[final], poses, args.regenerate)
        if args.final_radius:
            r_final = float(args.final_radius)
        r_final = min(r_final, radii[m] / 1.25)   # the final level must be closer than level m
        (levels_dir / "final_radius.json").write_text(json.dumps(r_final))
        radii.append(r_final)
        info["radii"] = list(radii)

        tmp = levels_dir / f"state_{final}_partial.pth"
        _, err, _ = measure_error(state[m], m, data[final], f"{m}_at_{final}", final)
        with timer.stage("refine", level=final):
            lod.lod_refine(state[m], tmp, m, final, r_final, model_path, pool(final), error=err, refine_frac=args.refine_frac)
        with timer.stage("train_level", level=final, iterations=args.final_iters):
            lod.lod_train(tmp, tmp, [data[final]], [final], levels_dir / "scratch", "cut", args.final_iters, level=final)

        # ---- one improvement round: high-error points from the full cloud + close-up views
        if not args.no_improve:
            meas = levels_dir / f"measure_{final}_improve"
            with timer.stage("measure", tag="improve"):
                lod.lod_measure(tmp, data[final], meas, final)
            with timer.stage("optimize"):
                poses, picked = lod.final_views(model_path, meas, args.final_views, budget_frac=args.add_frac)
            extra = levels_dir / "extra_final.npy"
            np.save(extra, picked)
            if poses:
                with timer.stage("capture_views", n_views=len(poses)):
                    capture_views(args.las_file, data[final], poses, "POINTS")
                # the dataset changed, so a rerun has to recapture it
                Path(data[final], "capture_params.json").unlink(missing_ok=True)
            with timer.stage("refine", level=final, extra=int(len(picked))):
                lod.lod_refine(tmp, tmp, m, final, r_final, model_path, pool(final), extra=extra)
            with timer.stage("train_level", level=final, iterations=args.improve_iters):
                lod.lod_train(tmp, tmp, [data[final]], [final], levels_dir / "scratch", "cut", args.improve_iters,
                              level=final)
        shutil.move(str(tmp), str(state[final]))
    else:
        radii.append(float(json.loads((levels_dir / "final_radius.json").read_text())))
        info["radii"] = list(radii)
    level_done(final)

    # ---- blend-aware fine-tune of the whole tree on the cameras of all levels
    out_state = model_path / "lod_state.pth"
    with timer.stage("train_blend", iterations=args.blend_iters):
        lod.lod_train(state[final], out_state, data, list(range(final + 1)), levels_dir / "scratch", "blend",
                      args.blend_iters, lr_scale=0.5,
                      ply=model_path / "point_cloud" / "iteration_blend" / "point_cloud.ply")
    # name the PLY folder by the total iteration count, like the compression pipeline
    ply_dir = model_path / "point_cloud" / "iteration_blend"
    total_iters = args.iters0 + m * args.level_iters + args.final_iters + \
        (0 if args.no_improve else args.improve_iters) + args.blend_iters
    final_dir = model_path / "point_cloud" / f"iteration_{total_iters}"
    shutil.rmtree(final_dir, ignore_errors=True)
    ply_dir.rename(final_dir)

    # quality of every cut at its own level's cameras (after the fine-tune)
    for k in range(final + 1):
        meas = levels_dir / f"measure_final_{k}"
        with timer.stage("measure", tag=f"final_{k}"):
            lod.lod_measure(out_state, data[k], meas, k, save_maps=False)
        info["levels"][k]["psnr_cut_own_views"] = lod.mean_quality(meas)
        info["levels"][k]["radius"] = radii[k]
    info["tree"] = json.loads(out_state.with_suffix(".json").read_text())   # written by lod_train.py
    (model_path / "lod.json").write_text(json.dumps(lod.to_jsonable(info), indent=2))

    eval_dir = Path(args.eval_dir or Path(args.work_root, f"{name}_eval"))
    if (eval_dir / "eval.json").exists():
        for mode in ("blend", "finest"):
            with timer.stage("evaluate_gt", lod=mode):
                evaluate(model_path, args.las_file, eval_dir, args.sh_degree, lod=mode)

    for d in levels_dir.glob("measure_*"):
        shutil.rmtree(d, ignore_errors=True)
    for f in ["points.npy", "colors.npy", "normals.npy"]:
        Path(model_path, f).unlink(missing_ok=True)
    print(json.dumps(lod.to_jsonable(info["levels"]), indent=2))
    timer.save()
    timer.print_summary()


if __name__ == "__main__":
    main()
