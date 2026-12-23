"""Render the views of a dataset (GT captured from the point cloud) with a LOD model in several modes and,
optionally, a flat 3DGS model at several SH degrees; per view and mode PSNR, SSIM, number of Gaussians drawn
(sent to the rasterizer), visible (inside the view) and render time. Used by experiments/lod_distance.py.

python lod_eval.py -s <gt data> --scratch <dir> --out results.json --lod_model output/<name>_lod_sh3 \
    --modes blend finest 0 1 2 3 --flat_ply output/<name>_sh3_cr10/point_cloud/iteration_N/point_cloud.ply --flat_sh 0 3
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaussian-splatting"))
from gaussian_renderer import render, GaussianModel
from utils.image_utils import psnr
from utils.loss_utils import ssim
import lod_tree as lt


def run(view, gm, pipe, bg):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    out = render(view, gm, pipe, bg)
    end.record()
    torch.cuda.synchronize()
    img = out["render"].clamp(0, 1)
    gt = view.original_image[0:3].cuda()   # premultiplied, i.e. over the same black background
    return {"psnr": float(psnr(img[None], gt[None]).mean()), "ssim": float(ssim(img, gt)),
            "drawn": int(gm.get_xyz.shape[0]), "visible": int((out["radii"] > 0).sum()),
            "ms": float(start.elapsed_time(end))}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("-s", "--source", required=True)
    p.add_argument("--scratch", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lod_model")
    p.add_argument("--modes", nargs="+", default=["blend", "finest"], help="blend, finest or cut levels")
    p.add_argument("--flat_ply")
    p.add_argument("--flat_sh", type=int, nargs="+", default=[3])
    a = p.parse_args()

    s = lt.load_state(Path(a.lod_model, "lod_state.pth")) if a.lod_model else None
    flat = None
    if a.flat_ply:
        flat = GaussianModel(max(a.flat_sh))
        flat.load_ply(a.flat_ply)
    views = lt.load_views(a.source, a.scratch, s["sh_degree"] if s else max(a.flat_sh))
    pipe = lt.pipeline_params()
    bg = torch.zeros(3, device="cuda")

    rows = []
    for i, view in enumerate(views):
        res = {}
        if s is not None:
            for mode in a.modes:
                gm, _ = lt.lod_model_for_view(s, view, mode if mode in ("blend", "finest") else int(mode))
                res[mode if mode in ("blend", "finest") else f"cut{mode}"] = run(view, gm, pipe, bg)
        if flat is not None:
            for d in a.flat_sh:
                flat.active_sh_degree = d
                res[f"flat_sh{d}"] = run(view, flat, pipe, bg)
        rows.append({"name": view.image_name, "center": view.camera_center.tolist(), "results": res})
        print(f"{i + 1}/{len(views)} " + "  ".join(f"{k}: {v['psnr']:.2f} dB / {v['drawn']}" for k, v in res.items()),
              flush=True)
    Path(a.out).write_text(json.dumps({"views": rows}, indent=2))


if __name__ == "__main__":
    main()
