"""Render cut(k) of a LOD state at the cameras of a dataset and write the per-view / per-pixel error, in the same
layout as measure_views.py, so gs_pipeline.optimization reads it unchanged:
  <out>/cameras.json         cameras in error map order (written by Scene)
  <out>/scores.json          {"00000": {"psnr": <MSE>, ...}, ...}
  <out>/psnr/<idx>.npy       per-pixel squared error, unless --no_maps
  <out>/cut.ply              the measured Gaussians (optimization.optimize reads their centres)

python lod_measure.py --state s1.pth -s <level_2 data> --out <dir> --cut 1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaussian-splatting"))
from gaussian_renderer import render
from checkpoint_io import save_ply
import lod_tree as lt
from measure_views import as_png, SPARSE_ADAM_AVAILABLE


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", required=True)
    p.add_argument("-s", "--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cut", type=int, required=True)
    p.add_argument("--no_maps", action="store_true")
    args = p.parse_args()

    s = lt.load_state(args.state)
    out = Path(args.out)
    maps_dir = out / "psnr"
    maps_dir.mkdir(parents=True, exist_ok=True)
    views = lt.load_views(args.source, out, s["sh_degree"])
    gm, idx = lt.view_model(s, lt.cut_weights(s, args.cut))
    bg = torch.zeros(3, device="cuda")
    pipe = lt.pipeline_params()

    scores = {}
    for i, view in enumerate(views):
        img = render(view, gm, pipe, bg, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
        se = ((as_png(img) - as_png(view.original_image[0:3].cuda())) ** 2).mean(0)
        name = f"{i:05d}"
        scores[name] = {"psnr": float(se.mean()), "ssim": None, "lpips": None}
        if not args.no_maps:
            np.save(maps_dir / f"{name}.npy", se.cpu().numpy())
    (out / "scores.json").write_text(json.dumps(scores, indent=2))
    save_ply(str(out / "cut.ply"), s["xyz"][idx], s["f_dc"][idx], s["f_rest"][idx],
             s["opacity"][idx], s["scaling"][idx], s["rotation"][idx])
    mse = np.mean([v["psnr"] for v in scores.values()])
    print(f"cut({args.cut}): {len(idx)} Gaussians, {len(views)} views, mean PSNR {-10 * np.log10(mse + 1e-10):.2f} -> {out}")


if __name__ == "__main__":
    main()
