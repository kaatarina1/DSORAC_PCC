"""Render Gaussian models along given cameras for the pipeline video (scripts/make_pipeline_video.py).

The Gaussians are rendered exactly as they are stored (no scale changes). Jobs come from a JSON file:
{
  "width": 1280, "height": 720, "fovy_deg": 45, "sh_degree": 3, "background": [r, g, b],
  "segments": [{"ply": ".../x.ply", "out_dir": ".../raw/shot_03",
                "frames": [{"index": 120, "eye": [x, y, z], "target": [x, y, z]}, ...]}, ...],
  "views":    [{"ply": ".../x.ply", "out": ".../inset.png", "camera": <3DGS cameras.json entry>, "scale": 0.5}]
}
Every frame is written to <out_dir>/<index:05d>.png; existing files are skipped, so an interrupted job resumes.

python gaussian_splatting_utils/render_orbit.py --jobs jobs.json
"""
import sys
import json
import math
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaussian-splatting"))

import numpy as np
import torch
import torchvision
from scene.gaussian_model import GaussianModel
from scene.cameras import MiniCam
from gaussian_renderer import render
from utils.graphics_utils import getWorld2View2, getProjectionMatrix
from render_views import make_perspective_camera


def camera_from_json(cam, scale=1.0, znear=0.01, zfar=1000.0):
    """MiniCam of a 3DGS cameras.json entry (rotation = camera-to-world, see utils/camera_utils.camera_to_JSON)."""
    w, h = round(cam["width"] * scale), round(cam["height"] * scale)
    fovx = 2 * math.atan(cam["width"] / (2 * cam["fx"]))
    fovy = 2 * math.atan(cam["height"] / (2 * cam["fy"]))
    R_c2w = np.array(cam["rotation"])
    T = -R_c2w.T @ np.array(cam["position"])
    world_view = torch.tensor(getWorld2View2(R_c2w, T)).transpose(0, 1).float().cuda()
    proj = getProjectionMatrix(znear, zfar, fovx, fovy).transpose(0, 1).cuda()
    full_proj = world_view.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
    return MiniCam(w, h, fovy, fovx, znear, zfar, world_view, full_proj)


def load(ply, sh_degree):
    gaussians = GaussianModel(sh_degree)
    gaussians.load_ply(str(ply))
    return gaussians


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", required=True)
    a = p.parse_args()
    jobs = json.loads(Path(a.jobs).read_text())

    pipe = argparse.Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=False)
    bg = torch.tensor(jobs.get("background", [0, 0, 0]), dtype=torch.float32, device="cuda")
    W, H, fovy = jobs["width"], jobs["height"], math.radians(jobs["fovy_deg"])
    # Large scenes: the far plane must reach the whole orbit
    zfar = float(jobs.get("zfar", 1e4))

    cache = {}   # several segments may use the same model
    def model(ply):
        if ply not in cache:
            cache.clear()
            torch.cuda.empty_cache()
            cache[ply] = load(ply, jobs["sh_degree"])
            print(f"loaded {ply} ({cache[ply].get_xyz.shape[0]} Gaussians)", flush=True)
        return cache[ply]

    for seg in jobs.get("segments", []):
        out_dir = Path(seg["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        todo = [f for f in seg["frames"] if not (out_dir / f"{f['index']:05d}.png").exists()]
        if not todo:
            continue
        gaussians = model(seg["ply"])
        for f in todo:
            view = make_perspective_camera(f["eye"], f["target"], W, H, fovy, zfar=zfar)
            img = render(view, gaussians, pipe, bg)["render"].clamp(0, 1)
            torchvision.utils.save_image(img, out_dir / f"{f['index']:05d}.png")
        print(f"{out_dir.name}: {len(todo)} frames", flush=True)

    for v in jobs.get("views", []):
        out = Path(v["out"])
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        view = camera_from_json(v["camera"], v.get("scale", 1.0), zfar=zfar)
        vbg = torch.tensor(v["background"], dtype=torch.float32, device="cuda") if "background" in v else bg
        img = render(view, model(v["ply"]), pipe, vbg)["render"].clamp(0, 1)
        torchvision.utils.save_image(img, out)
        print(f"view -> {out}", flush=True)


if __name__ == "__main__":
    main()
