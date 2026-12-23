"""LOD of a whole aerial tile, built from small subtiles (scripts/prepare_tile.py output).

1. subtiles  lod_pipeline.py on every subtile (core + buffer), unchanged except that all subtiles share the camera
             schedule: --h = the largest main-hemisphere radius over the subtiles, final radius h / radius_factor,
             always terrain (hemisphere + quadrants). Every subtile is independent, so the work can be split over
             several processes / GPUs with --part i/n.
2. merge     every subtile tree is translated to the tile frame and cropped to its core by whole subtrees (a
             Gaussian is kept when its level 0 ancestor lies in the core), then all are concatenated
             (gaussian_splatting_utils/lod_merge.py).
3. finetune  blend-aware fine-tune of the merged tree on views of the whole tile, captured from the tile LAS,
             so the seams between subtiles are trained with both sides present. Camera targets per level are
             on a grid whose spacing grows with the level's camera radius (one target per subtile at radius h,
             per 2 x 2 subtiles at 2h, ...; per subtile quadrant at the final level). Every 8th view is held out,
             blend / finest quality on the held-out views is reported before and after the fine-tune.

python tile_lod_pipeline.py D:/Katarina/GKOT_394_88_tiles
python tile_lod_pipeline.py D:/Katarina/GKOT_394_88_tiles --part 0/2 --stages subtiles     # GPU / process 1
python tile_lod_pipeline.py D:/Katarina/GKOT_394_88_tiles --part 1/2 --stages subtiles     # GPU / process 2
python tile_lod_pipeline.py D:/Katarina/GKOT_394_88_tiles --stages merge finetune
Other arguments (e.g. --level_iters 4000) are passed to lod_pipeline.py.

Outputs in <tiles>/output/<tile>_lod_sh<d>/: lod_state.pth (the tile, read by lod_viewer.py, lod_eval.py,
render_views.py --lod), merged/lod_state.pth (before the fine-tune), point_cloud/iteration_<n>/ (PLY + lod.npz),
lod.json (schedule, frame, subtiles, quality before / after the fine-tune).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import laspy
import numpy as np

from gs_pipeline import lod
from gs_pipeline.config import GS_UTILS, REPO_ROOT
from gs_pipeline.dataset import read_point_cloud, half_fov_horizontal, scene_layout, floor_height
from gs_pipeline.gs_runner import run_in_gs_env
from gs_pipeline.timing import StageTimer


def las_frame(path):
    """Centre of the frame read_point_cloud / LasLoader put a LAS in: x - cx, z - zmin, -y - cy' (see dataset.py)."""
    las = laspy.read(str(path))
    x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
    return {"cx": float((x.min() + x.max()) / 2), "cy": float((y.min() + y.max()) / 2), "zmin": float(z.min())}


def to_tile(fr_sub, fr_tile):
    """Translation from a subtile frame to the tile frame (frame axes: x = east, y = up, z = -north)."""
    return [fr_sub["cx"] - fr_tile["cx"], fr_sub["zmin"] - fr_tile["zmin"], -(fr_sub["cy"] - fr_tile["cy"])]


def core_in_tile(core, fr_tile):
    x0, x1, y0, y1 = core
    return [x0 - fr_tile["cx"], x1 - fr_tile["cx"], -(y1 - fr_tile["cy"]), -(y0 - fr_tile["cy"])]


def schedule(tiles, layouts_path, timer):
    """Common h (largest over the subtiles) and the frames of every LAS, cached in layouts_path."""
    if layouts_path.exists():
        return json.loads(layouts_path.read_text())
    out = {"subtiles": {}}
    with timer.stage("schedule"):
        for t in tiles["subtiles"]:
            las = Path(tiles["dir"], "subtiles", f"{t['name']}.las")
            xyz, _, bb_min, bb_max, _ = read_point_cloud(las)
            layout = scene_layout(xyz, bb_min, bb_max, half_fov_horizontal(), force_terrain=True)
            out["subtiles"][t["name"]] = {"h": layout["h"], "frame": las_frame(las)}
        out["tile_frame"] = las_frame(tiles["las"])
        out["h"] = max(v["h"] for v in out["subtiles"].values())
    layouts_path.write_text(json.dumps(out, indent=2))
    return out


def finetune_poses(xyz, tiles, radii, h, m, cams_final, seed=0):
    """Per level k: targets on a grid of cell size size * radii[k] / radii[m] over the tile (one per subtile at
    level m), cams_final * 2^(final - k) Fibonacci directions per target with a random azimuth phase."""
    rng = np.random.default_rng(seed)
    final = len(radii) - 1
    size = tiles["size"]
    lo, hi = xyz.min(0), xyz.max(0)
    lift = 0.02 * (hi[1] - lo[1])
    per_level = []
    for k, r in enumerate(radii):
        cell = size * r / radii[m]
        gx, gz = max(1, int(round((hi[0] - lo[0]) / cell))), max(1, int(round((hi[2] - lo[2]) / cell)))
        xs = lo[0] + (np.arange(gx) + 0.5) * (hi[0] - lo[0]) / gx
        zs = lo[2] + (np.arange(gz) + 0.5) * (hi[2] - lo[2]) / gz
        n_cams = int(cams_final * 2 ** (final - k))
        poses = []
        for tx in xs:
            for tz in zs:
                t = np.array([tx, floor_height(xyz, tx, tz, cell / 2) + lift, tz])
                for u in lod.fibonacci_dirs(n_cams, False, phase=rng.uniform(0, 2 * np.pi)):
                    poses.append((t + u * r, t, r / h))
        per_level.append(poses)
    return per_level


def crop_las(src, dst, cores):
    """Points of src inside the union of the cores (x0, x1, y0, y1 in LAS coordinates)."""
    las = laspy.read(str(src))
    x, y = np.asarray(las.x), np.asarray(las.y)
    keep = np.zeros(len(x), dtype=bool)
    for x0, x1, y0, y1 in cores:
        keep |= (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    out = laspy.LasData(las.header)
    out.points = las.points[keep].copy()
    out.write(str(dst))


def mean_results(path):
    rows = json.loads(Path(path).read_text())["views"]
    modes = rows[0]["results"].keys()
    return {m: {k: float(np.mean([r["results"][m][k] for r in rows])) for k in ("psnr", "ssim", "drawn")} for m in modes}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tiles_dir", help="output folder of scripts/prepare_tile.py")
    p.add_argument("--stages", nargs="+", default=["subtiles", "merge", "finetune"],
                   choices=["subtiles", "merge", "finetune"])
    p.add_argument("--part", default="0/1", help="i/n: this process runs every n-th subtile starting at i")
    p.add_argument("--only", nargs="+", help="subtile names (e.g. GKOT_394_88_x3_y4) to run / merge, default all")
    p.add_argument("--sh_degree", type=int, default=3)
    p.add_argument("--far_levels", type=int, default=2)
    p.add_argument("--radius_factor", type=float, default=2.0)
    p.add_argument("--ft_cams", type=int, default=6, help="fine-tune views per target at the final level "
                                                          "(x2 per coarser level, whose targets are 4x fewer)")
    p.add_argument("--ft_iters", type=int, default=8000)
    p.add_argument("--ft_tag", default="", help="write the fine-tuned model to <tile model>_<tag> instead, starting "
                                                 "from the same merged tree and views (keeps the default result)")
    p.add_argument("--regenerate", action="store_true")
    args, passthrough = p.parse_known_args()

    tiles_dir = Path(args.tiles_dir).resolve()
    tiles = json.loads((tiles_dir / "tiles.json").read_text())
    tiles["dir"] = str(tiles_dir)
    names = [t["name"] for t in tiles["subtiles"]]
    if args.only:
        names = [n for n in names if n in args.only]
    i, n = map(int, args.part.split("/"))
    timer = StageTimer(tiles_dir / "output" / f"timings_{'_'.join(args.stages)}_{i}of{n}.json")
    sched = schedule(tiles, tiles_dir / "subtile_layouts.json", timer)
    h = sched["h"]
    r_final = h / args.radius_factor
    print(f"common h {h:.2f} (subtiles {min(v['h'] for v in sched['subtiles'].values()):.2f} .. {h:.2f}), "
          f"final radius {r_final:.2f}")

    def sub_model(name):
        return tiles_dir / "output" / f"{name}_lod_sh{args.sh_degree}"

    # ---- 1. every subtile with the common schedule
    if "subtiles" in args.stages:
        for name in names[i::n]:
            if (sub_model(name) / "lod.json").exists():
                print(f"{name}: done")
                continue
            cmd = [sys.executable, str(REPO_ROOT / "lod_pipeline.py"), str(tiles_dir / "subtiles" / f"{name}.las"),
                   "--work_root", str(tiles_dir), "--sh_degree", str(args.sh_degree), "--terrain",
                   "--h", str(h), "--final_radius", str(r_final), "--far_levels", str(args.far_levels),
                   "--radius_factor", str(args.radius_factor), *(["--regenerate"] if args.regenerate else []),
                   *passthrough]
            with timer.stage("subtile", subtile=name):
                subprocess.run(cmd, check=True, cwd=REPO_ROOT)
            timer.save()

    done = [nm for nm in names if (sub_model(nm) / "lod.json").exists()]
    if not ("merge" in args.stages or "finetune" in args.stages):
        timer.save()
        timer.print_summary()
        return
    missing = [t["name"] for t in tiles["subtiles"] if t["name"] not in done]
    region, gt_las, frame = tiles["name"], tiles["las"], sched["tile_frame"]
    if missing:
        # partial: the region is the union of the finished cores, its GT comes from the tile LAS cropped to it
        print(f"{len(missing)} subtiles are not finished, merging the {len(done)} finished ones: {', '.join(done)}")
        region = f"{tiles['name']}_part{len(done)}"
        gt_las = tiles_dir / f"{region}.las"
        cores = [t["core"] for t in tiles["subtiles"] if t["name"] in done]
        marker = tiles_dir / f"{region}.json"
        if not gt_las.exists() or not marker.exists() or json.loads(marker.read_text()) != done:
            crop_las(tiles["las"], gt_las, [[max(c[0], -1e9), min(c[1], 1e9), max(c[2], -1e9), min(c[3], 1e9)] for c in cores])
            marker.write_text(json.dumps(done))
        frame = las_frame(gt_las)
    model_path = tiles_dir / "output" / f"{region}_lod_sh{args.sh_degree}"
    model_path.mkdir(parents=True, exist_ok=True)
    radii = json.loads((sub_model(done[0]) / "lod.json").read_text())["radii"]
    m = args.far_levels
    final = len(radii) - 1
    data_root = tiles_dir / f"{region}_lod"
    merged = model_path / "merged" / "lod_state.pth"
    info = {"tile": tiles["name"], "region": region, "las": str(gt_las), "origin": tiles["origin"], "frame": frame,
            "radii": radii, "subtile_size": tiles["size"], "buffer": tiles["buffer"], "subtiles": done}

    # ---- 2. merge
    if "merge" in args.stages:
        spec = [{"state": str(sub_model(nm) / "lod_state.pth"),
                 "offset": to_tile(sched["subtiles"][nm]["frame"], frame),
                 "core": core_in_tile(next(t["core"] for t in tiles["subtiles"] if t["name"] == nm), frame)}
                for nm in done]
        spec_path = model_path / "merge.json"
        spec_path.write_text(json.dumps(spec, indent=2))
        with timer.stage("merge", subtiles=len(done)):
            run_in_gs_env(GS_UTILS / "lod_merge.py", "--spec", spec_path, "--out_state", merged)

    # ---- 3. fine-tune on views of the whole tile
    if "finetune" in args.stages:
        xyz, _, bb_min, bb_max, _ = read_point_cloud(gt_las)
        per_level = finetune_poses(xyz[::8], tiles, radii, h, m, args.ft_cams)
        train_dirs, eval_dirs = [], []
        for k, poses in enumerate(per_level):
            hold = np.arange(len(poses)) % 8 == 7
            for name, sel, dirs in (("finetune", ~hold, train_dirs), ("heldout", hold, eval_dirs)):
                d = data_root / f"{name}_level_{k}"
                with timer.stage("capture", set=name, level=k, views=int(sel.sum())):
                    lod.capture_poses(gt_las, d, [q for q, s in zip(poses, sel) if s], args.regenerate)
                dirs.append(d)

        ft_path = model_path.with_name(f"{model_path.name}_{args.ft_tag}") if args.ft_tag else model_path
        ft_path.mkdir(parents=True, exist_ok=True)

        def evaluate(model_dir, tag):
            res = {}
            for k, d in enumerate(eval_dirs):
                out = ft_path / "eval" / f"{tag}_level_{k}.json"
                out.parent.mkdir(exist_ok=True)
                with timer.stage("evaluate", model=tag, level=k):
                    run_in_gs_env(GS_UTILS / "lod_eval.py", "-s", d, "--scratch", ft_path / "eval" / "scratch",
                                  "--out", out, "--lod_model", model_dir, "--modes", "blend", "finest")
                res[k] = mean_results(out)
            return res

        base_info = model_path / "lod.json"
        if args.ft_tag and base_info.exists() and "heldout_before" in json.loads(base_info.read_text()):
            # same merged tree and held-out views as the default result: reuse its "before" numbers
            before = json.loads(base_info.read_text())["heldout_before"]
            info["heldout_before"] = {int(k): v for k, v in before.items()}
        else:
            info["heldout_before"] = evaluate(merged.parent, "merged")
        out_state = ft_path / "lod_state.pth"
        ply = ft_path / "point_cloud" / f"iteration_ft{args.ft_iters}" / "point_cloud.ply"
        with timer.stage("train_blend", iterations=args.ft_iters):
            lod.lod_train(merged, out_state, train_dirs, list(range(final + 1)), data_root / "scratch", "blend",
                          args.ft_iters, lr_scale=0.5, ply=ply)
        info["heldout_after"] = evaluate(ft_path, "finetuned")
        info["merged"], info["ft_iters"] = str(merged), args.ft_iters
        info["tree"] = json.loads(out_state.with_suffix(".json").read_text())
        info["finetune_views"] = [len(q) for q in per_level]
        layout = scene_layout(xyz, bb_min, bb_max, half_fov_horizontal(), force_terrain=True)
        info["layout"] = lod.to_jsonable({"target": layout["target"], "h": h, "tile_h": layout["h"]})
        (ft_path / "lod.json").write_text(json.dumps(lod.to_jsonable(info), indent=2))

        print(f"\nheld-out views, PSNR blend / finest (dB), before -> after the tile fine-tune")
        for k in range(final + 1):
            b, a = info["heldout_before"][k], info["heldout_after"][k]
            print(f"level {k} (r = {radii[k]:.0f}): blend {b['blend']['psnr']:.2f} -> {a['blend']['psnr']:.2f}   "
                  f"finest {b['finest']['psnr']:.2f} -> {a['finest']['psnr']:.2f}   drawn {a['blend']['drawn']:.0f}")
    timer.save()
    timer.print_summary()


if __name__ == "__main__":
    main()
