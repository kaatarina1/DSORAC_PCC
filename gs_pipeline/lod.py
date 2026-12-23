"""Level of detail (LOD) construction, the pipeline-env side. The Gaussians themselves are handled by
gaussian_splatting_utils/lod_*.py in the gaussian_splatting env, see lod_tree.py there for the format.

Levels (k = 0 .. m + 1, m = far_levels):
  k <= m   one (hemi)sphere of cameras around the scene target at radius radii[k] = h * factor^(m - k),
           so level m is the main hemisphere of the compression pipeline (radius h, whole scene in view)
  m + 1    final level: the quadrant hemispheres of the compression pipeline, only those whose part of the
           scene had the highest error at level m (object scenes have no quadrants, they get error-driven
           close-up views instead)
The point sample (pool) of level k is every sampling[k]-th point, sampling[k] = final_sampling * sampling_factor^(m+1-k).
"""
import json
import shutil
from pathlib import Path

import numpy as np

from gs_pipeline import optimization as opt_util
from gs_pipeline.config import FOV, H, W, GS_UTILS
from gs_pipeline import dataset
from gs_pipeline.dataset import capture_sphere, capture_views, in_quadrant
from gs_pipeline.gs_runner import run_in_gs_env


def fibonacci_dirs(n, full_sphere, min_elev_deg=20, phase=0.0):
    """n unit directions on a Fibonacci (hemi)sphere, y up; the hemisphere starts min_elev_deg above the horizon."""
    i = np.arange(n) + 0.5
    lo = -1.0 if full_sphere else np.sin(np.radians(min_elev_deg))
    y = lo + (1 - lo) * i / n
    r = np.sqrt(1 - y ** 2)
    phi = i * np.pi * (3 - np.sqrt(5)) + phase
    return np.stack([r * np.cos(phi), y, r * np.sin(phi)], 1)


def focal_ref():
    return H / (2 * np.tan(np.deg2rad(FOV / 2)))


def level_radii(h, far_levels, factor):
    return [float(h * factor ** (far_levels - k)) for k in range(far_levels + 1)]


def level_sampling(far_levels, final_sampling, factor):
    return [int(final_sampling * factor ** (far_levels + 1 - k)) for k in range(far_levels + 2)]


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def cached_capture(out, params, capture, regenerate=False):
    """Run capture() into an empty out unless out/capture_params.json already equals params."""
    out = Path(out)
    marker = out / "capture_params.json"
    params = to_jsonable(params)
    if dataset.LAYER_MASKS:   # only added when set, so markers of unmasked datasets still match
        params["layerMasks"] = dataset.LAYER_MASKS
    if not regenerate and marker.exists() and json.loads(marker.read_text()) == params:
        print(f"Reusing dataset {out}")
        return
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    capture()
    marker.write_text(json.dumps(params, indent=2))


def capture_level(las_file, out, layout, radius, n_cams, sampling_rate, regenerate=False):
    params = {"lasFile": str(Path(las_file).resolve()), "W": W, "H": H, "FOV": FOV, "target": layout["target"],
              "radius": radius, "n_cams": n_cams, "full_sphere": layout["full_sphere"], "sampling": sampling_rate}
    cached_capture(out, params, lambda: capture_sphere(las_file, out, layout["target"], radius, n_cams,
                                                       layout["full_sphere"], radius / layout["h"], sampling_rate),
                   regenerate)


def point_error(points, normals, meas_dir):
    """Error of the measured views (lod_measure.py output) projected to points; -1 where no view sees a point."""
    cameras = opt_util.load_cameras(Path(meas_dir, "cameras.json"))
    E, C = opt_util.compute_point_error(points, normals, cameras, meas_dir, "psnr")
    E[C == 0] = -1
    return E


def select_quadrants(layout, points, E, mass=0.75):
    """Quadrants sorted by their share of the error, as many as needed to hold `mass` of it (at least one)."""
    seen = E > 0
    shares = np.array([E[seen & in_quadrant(points, q)].sum() for q in layout["quadrants"]])
    shares = shares / max(shares.sum(), 1e-12)
    order = np.argsort(-shares)
    n = int(np.searchsorted(np.cumsum(shares[order]), mass) + 1)
    chosen = [layout["quadrants"][i] for i in sorted(order[:n])]
    print("quadrant error shares " + ", ".join(f"{q['signs']}: {s:.2f}" for q, s in zip(layout["quadrants"], shares))
          + f" -> capturing {len(chosen)}")
    return chosen


def mean_quality(meas_dir):
    scores = json.loads(Path(meas_dir, "scores.json").read_text())
    mse = np.array([v["psnr"] for v in scores.values()])
    return float((-10 * np.log10(mse + 1e-10)).mean())


# ---------------------------------------------------------------- gaussian_splatting env

def lod_init(checkpoint, out_state, radius, summary=None):
    run_in_gs_env(GS_UTILS / "lod_refine.py", "--init_checkpoint", checkpoint, "--out_state", out_state,
                  "--radius", radius, "--focal_ref", focal_ref(), *(["--summary", summary] if summary else []))


def lod_refine(state, out_state, parent_cut, new_level, radius, model_dir, pool, error=None, extra=None,
               refine_frac=0.5, summary=None):
    args = ["--state", state, "--out_state", out_state, "--parent_cut", parent_cut, "--new_level", new_level,
            "--radius", radius, "--points", Path(model_dir, "points.npy"), "--colors", Path(model_dir, "colors.npy"),
            "--pool", pool, "--refine_frac", refine_frac]
    if error is not None:
        args += ["--error", error]
    if extra is not None:
        args += ["--extra", extra]
    if summary:
        args += ["--summary", summary]
    run_in_gs_env(GS_UTILS / "lod_refine.py", *args)


def lod_train(state, out_state, sources, levels, scratch, mode, iterations, level=None, lr_scale=1.0, ply=None):
    args = ["--state", state, "--out_state", out_state, "--sources", *sources, "--levels", *levels,
            "--scratch", scratch, "--mode", mode, "--iterations", iterations, "--lr_scale", lr_scale]
    if level is not None:
        args += ["--level", level]
    if ply:
        args += ["--ply", ply]
    run_in_gs_env(GS_UTILS / "lod_train.py", *args)


def lod_measure(state, source, out, cut, save_maps=True):
    shutil.rmtree(out, ignore_errors=True)
    run_in_gs_env(GS_UTILS / "lod_measure.py", "--state", state, "-s", source, "--out", out, "--cut", cut,
                  *([] if save_maps else ["--no_maps"]))


def final_views(model_dir, meas_dir, n_views, budget_frac=0.0, stride=2, seed=0):
    """Error-driven close-up views (and, with budget_frac > 0, high-error points to add) from optimization.optimize."""
    return opt_util.optimize(model_dir, meas_dir, Path(meas_dir, "cut.ply"), "psnr", budget_frac=budget_frac,
                             n_views=n_views, stride=stride, seed=seed, radius_ratio=0.25,
                             cameras_path=Path(meas_dir, "cameras.json"))


def capture_poses(las_file, out, poses, regenerate=False):
    params = {"lasFile": str(Path(las_file).resolve()), "W": W, "H": H, "FOV": FOV,
              "poses": [[list(map(float, e)), list(map(float, t)), float(r)] for e, t, r in poses]}
    cached_capture(out, params, lambda: capture_views(las_file, out, poses, "POINTS"), regenerate)
