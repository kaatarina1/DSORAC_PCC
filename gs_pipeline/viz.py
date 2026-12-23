"""Snapshots of the pipeline state for the pipeline video (scripts/make_pipeline_video.py).

Only used with pipeline.py --save_viz. Everything goes into <model_path>/viz and nothing the pipeline itself reads
is changed or moved, so a run with --save_viz trains and evaluates exactly like one without it:

  viz/cameras_initial.json          training cameras of the base dataset (3DGS cameras.json after train_initial)
  viz/train/iteration_<n>.ply       early Gaussians of the initial training (VIZ_TRAIN_ITERATIONS)
  viz/round_<k>/trained.ply         model that loop k measured (before pruning)
  viz/round_<k>/pruned.ply          after prune_gaussians
  viz/round_<k>/added.ply           after add_gaussians (missing with --no_new_points)
  viz/round_<k>/error_view.*        per-pixel error map + camera + GT image of the worst training view
  viz/round_<k>/E.npy, ...          per-point error, clusters, candidate / chosen views, picked points (optimize)
  viz/final.ply                     the final model
"""
import glob
import json
import shutil
from pathlib import Path

import numpy as np

# Early iterations of the initial training saved for the video. Iteration 1 is the initialization: one Adam step
# after creating one Gaussian per sampled point, so the Gaussians are practically the initial ones.
VIZ_TRAIN_ITERATIONS = [1, 500, 1500, 4000, 9000]


def ply_of(model_path, iteration):
    return Path(model_path, "point_cloud", f"iteration_{iteration}", "point_cloud.ply")


def save_initial(viz_dir, model_path, iterations):
    """Move the extra early iterations out of point_cloud/ (so latest_gaussian_ply and the rest of the pipeline
    see exactly what a normal run sees) and keep the initial training cameras."""
    (viz_dir / "train").mkdir(parents=True, exist_ok=True)
    for it in iterations:
        src = ply_of(model_path, it)
        shutil.move(src, viz_dir / "train" / f"iteration_{it}.ply")
        shutil.rmtree(src.parent, ignore_errors=True)
    shutil.copy(Path(model_path, "cameras.json"), viz_dir / "cameras_initial.json")


def snapshot_ply(model_path, iteration, dst):
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ply_of(model_path, iteration), dst)


def save_error_view(round_dir, model_path, method_dir, data_dir, metric, names):
    """Per-pixel error map of the worst training view, with its camera and GT image (the maps themselves are
    deleted by the pipeline after optimize)."""
    scores = json.loads(Path(method_dir, "scores.json").read_text())
    values = {n: scores[n][metric] for n in names if n in scores and scores[n][metric] is not None}
    if not values:
        return
    # scores hold MSE for psnr and LPIPS for lpips (lower is better), SSIM for ssim (higher is better)
    name = (min if metric == "ssim" else max)(values, key=values.get)
    err_path = Path(method_dir, metric, f"{name}.npy")
    if not err_path.exists():
        return
    shutil.copy(err_path, round_dir / "error_view.npy")
    # Error map <i> belongs to the camera with id i in cameras.json (see optimization.load_cameras)
    cams = sorted(json.loads(Path(model_path, "cameras.json").read_text()), key=lambda c: c["id"])
    cam = cams[int(name)]
    # img_name may or may not include the extension (it does for the captured .png views)
    gt = Path(data_dir, "images", cam["img_name"])
    if not gt.is_file():
        gt = next(iter(Path(data_dir, "images").glob(f"{glob.escape(cam['img_name'])}.*")), None)
    if gt is not None:
        shutil.copy(gt, round_dir / f"error_view_gt{gt.suffix}")
    (round_dir / "error_view.json").write_text(json.dumps(
        {"name": name, "metric": metric, "value": values[name], "camera": cam,
         "gt": None if gt is None else f"error_view_gt{gt.suffix}"}, indent=2))
