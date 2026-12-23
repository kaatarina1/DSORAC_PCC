"""Render top-down orthographic patches of a LOD model in several LOD modes (for experiments/lod_ortho_scales.py).

spec.json:
  {"model": <dir with lod_state.pth>, "out": <dir>, "modes": ["blend", "finest", "levels", 0, 1, ...], "sh_degree": 3,
   "level_colors": [[r, g, b] per level] (for "levels": blend weights, each Gaussian in its level colour, white bg),
   "patches": [{"id": str, "x0": .., "x1": .., "z0": .., "z1": .., "width": px, "height": px}, ...]}
x / z are model coordinates (x = east, z = -north). The camera is the orthographic top-down camera of
render_views.py, so the blend sees an effective distance of f_ref * (metres per pixel).

Writes <out>/<mode>/<id>.png (RGB over black, no alpha) and <out>/counts.json:
  {mode: {id: {"drawn": Gaussians sent to the rasteriser (whole model),
               "in_patch": drawn Gaussians whose centre lies in the patch footprint,
               "in_patch_per_level": [...], "weight_in_patch": sum of their weights}}}

conda run -n gaussian_splatting python gaussian_splatting_utils/lod_ortho_render.py spec.json
"""
import sys
import json
from pathlib import Path

import numpy as np
import torch
import torchvision

import lod_tree as lt
from render_views import make_ortho_topdown_camera
from render_equirect import render_rgba

SH_C0 = 0.28209479177387814


def main(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    s = lt.load_state(Path(spec["model"], "lod_state.pth"))
    out = Path(spec["out"])
    pipe = lt.pipeline_params()
    bg = torch.zeros(3, device="cuda")
    n_levels = len(s["radii"])
    xyz = s["xyz"].detach()
    level_rgb = torch.tensor(spec.get("level_colors", [[0.8, 0.8, 0.8]] * n_levels), dtype=torch.float32, device="cuda")
    level_bg = torch.ones(3, device="cuda")
    counts = {}
    with torch.no_grad():
        for mode in spec["modes"]:
            mode_dir = out / str(mode)
            mode_dir.mkdir(parents=True, exist_ok=True)
            counts[str(mode)] = {}
            static = None
            level_map = mode == "levels"   # blend weights, each Gaussian coloured by its level
            if mode == "finest":
                static = lt.finest_mask(s).float()
            elif mode not in ("blend", "levels"):
                static = lt.cut_weights(s, int(mode))
            for p in spec["patches"]:
                w_px, h_px = p["width"], p["height"]
                cam = {"zoom": (p["z1"] - p["z0"]) / 2, "panX": (p["x0"] + p["x1"]) / 2, "panZ": (p["z0"] + p["z1"]) / 2}
                view = make_ortho_topdown_camera(cam, np.zeros(3), w_px, h_px, w_px / h_px)
                if static is None:
                    weights = lt.blend_weights(s, view.camera_center, lt.camera_focal(view))
                else:
                    weights = static
                gm, idx = lt.view_model(s, weights, active_sh_degree=spec.get("sh_degree"))
                if level_map:
                    gm._features_dc = ((level_rgb[s["level"][idx]] - 0.5) / SH_C0)[:, None, :]
                    gm._features_rest = torch.zeros_like(gm._features_rest)
                    gm.active_sh_degree = 0
                img = render_rgba(view, gm, pipe, level_bg if level_map else bg)[:3].clamp(0, 1)
                torchvision.utils.save_image(img, mode_dir / f"{p['id']}.png")

                c = xyz[idx]
                inside = (c[:, 0] >= p["x0"]) & (c[:, 0] < p["x1"]) & (c[:, 2] >= p["z0"]) & (c[:, 2] < p["z1"])
                lv = s["level"][idx][inside]
                counts[str(mode)][p["id"]] = {
                    "drawn": int(len(idx)),
                    "in_patch": int(inside.sum()),
                    "in_patch_per_level": torch.bincount(lv, minlength=n_levels).tolist(),
                    "weight_in_patch": float(weights[idx][inside].sum()),
                }
            print(f"mode {mode}: rendered {len(spec['patches'])} patches")
    (out / "counts.json").write_text(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
