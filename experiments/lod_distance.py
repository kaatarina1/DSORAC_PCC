"""Quality and number of drawn Gaussians as the camera comes closer, for a LOD model (lod_pipeline.py) and,
optionally, a flat model of the compression pipeline (pipeline.py) at several SH degrees.

Cameras are placed on n_dirs directions of a Fibonacci hemisphere (full sphere for objects) at distances
d * h from the scene target, h = radius at which the whole scene is in view. For terrain scenes the closer
cameras (d < 1) look at the quadrant targets in turn, so they do not all see the middle of the scene. GT is
captured from the point cloud with the same renderer as the training images.
Modes: blend (the LOD as it is meant to be used), finest (all leaves), cut0 .. cutL-1 (one level), flat_sh<d>.

python -m experiments.lod_distance data/pc/bezigrad_normals.las
python -m experiments.lod_distance data/pc/bezigrad_normals.las --flat_model output/bezigrad_normals_sh3_cr10 --flat_sh 0 1 2 3

Writes <lod_model>/distance_eval/{results.json, summary.json, quality_vs_distance.png}.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from gs_pipeline import lod
from gs_pipeline.config import GS_UTILS
from gs_pipeline.dataset import read_point_cloud, half_fov_horizontal, scene_layout
from gs_pipeline.evaluation import latest_gaussian_ply
from gs_pipeline.gs_runner import run_in_gs_env

# Categorical slots in fixed order (dataviz reference palette, light mode)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def make_poses(layout, distances, n_dirs):
    h = layout["h"]
    targets = [layout["target"]] + [q["target"] for q in layout["quadrants"]]
    poses, meta = [], []
    for d in distances:
        for j, u in enumerate(lod.fibonacci_dirs(n_dirs, layout["full_sphere"])):
            t = np.asarray(targets[1 + j % (len(targets) - 1)] if d < 1 and len(targets) > 1 else targets[0])
            poses.append((t + u * d * h, t, d))
            meta.append({"d": float(d), "dir": j})
    return poses, meta


def summarize(results, meta):
    by_mode = {}
    for row, m in zip(results["views"], meta):
        for mode, r in row["results"].items():
            by_mode.setdefault(mode, {}).setdefault(m["d"], []).append(r)
    out = {}
    for mode, per_d in by_mode.items():
        out[mode] = {str(d): {k: float(np.mean([r[k] for r in rs])) for k in ("psnr", "ssim", "drawn", "visible", "ms")}
                     for d, rs in sorted(per_d.items(), reverse=True)}
    return out


def plot(summary, path, h_label="h"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker
    except ImportError:
        print("matplotlib not installed, no plot")
        return
    modes = [m for m in ["blend", "finest"] + sorted(k for k in summary if k.startswith("cut"))
             + sorted(k for k in summary if k.startswith("flat")) if m in summary][:len(SERIES)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, label in [(axes[0], "psnr", "PSNR (dB)"), (axes[1], "drawn", "Gaussians drawn")]:
        for color, mode in zip(SERIES, modes):
            ds = [float(d) for d in summary[mode]]
            ax.plot(ds, [summary[mode][str(d)][key] for d in ds], color=color, lw=2, marker="o", ms=4,
                    label=mode, zorder=3 if mode == "blend" else 2)
        ax.set_xscale("log")
        ax.set_xticks(ds)
        ax.set_xticklabels([f"{d:g}" for d in ds])
        ax.minorticks_off()
        ax.invert_xaxis()   # left = far, right = close
        ax.set_xlabel(f"camera distance ({h_label}), coming closer ->")
        ax.set_title(label, loc="left", fontsize=11)
        ax.grid(True, color="#e6e5e0", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if key == "drawn":
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[1].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"plot -> {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("las_file")
    p.add_argument("--work_root", default=".")
    p.add_argument("--lod_model", help="default <work_root>/output/<name>_lod_sh3")
    p.add_argument("--flat_model", help="output folder of pipeline.py to compare with")
    p.add_argument("--flat_sh", type=int, nargs="+", default=[3])
    p.add_argument("--distances", type=float, nargs="+", default=[4, 2.8, 2, 1.4, 1, 0.7, 0.5, 0.35, 0.25],
                   help="camera distances in units of h")
    p.add_argument("--n_dirs", type=int, default=8)
    p.add_argument("--regenerate", action="store_true")
    a = p.parse_args()

    name = Path(a.las_file).stem
    lod_model = Path(a.lod_model or Path(a.work_root, "output", f"{name}_lod_sh3"))
    out = lod_model / "distance_eval"
    out.mkdir(parents=True, exist_ok=True)

    xyz, _, bb_min, bb_max, _ = read_point_cloud(a.las_file)
    layout = scene_layout(xyz, bb_min, bb_max, half_fov_horizontal())
    poses, meta = make_poses(layout, a.distances, a.n_dirs)
    gt_dir = Path(a.work_root, f"{name}_lod", "distance_gt")
    lod.capture_poses(a.las_file, gt_dir, poses, a.regenerate)

    n_levels = len(json.loads((lod_model / "lod.json").read_text())["radii"])
    args = ["-s", gt_dir, "--scratch", out / "scratch", "--out", out / "results.json",
            "--lod_model", lod_model, "--modes", "blend", "finest", *range(n_levels)]
    if a.flat_model:
        args += ["--flat_ply", latest_gaussian_ply(a.flat_model), "--flat_sh", *a.flat_sh]
    run_in_gs_env(GS_UTILS / "lod_eval.py", *args)

    results = json.loads((out / "results.json").read_text())
    assert len(results["views"]) == len(meta), "captured views and poses differ, rerun with --regenerate"
    summary = summarize(results, meta)
    (out / "summary.json").write_text(json.dumps({"h": layout["h"], "modes": summary}, indent=2))

    print(f"\n{'mode':<10}" + "".join(f"{d:>14}" for d in a.distances))
    for mode, per_d in summary.items():
        print(f"{mode:<10}" + "".join(f"{per_d[str(float(d))]['psnr']:>7.2f}/{per_d[str(float(d))]['drawn'] / 1e3:>5.0f}k"
                                      for d in a.distances))
    plot(summary, out / "quality_vs_distance.png")


if __name__ == "__main__":
    main()
