"""Quick assessment: does masking each DSORAC depth layer with SAM2 remove the halo?

Image-level only (no Gaussian training): renders the GT eval cameras of a scene with the layer
dump enabled, re-composites the layers offline with and without masks, and compares to the GT.

  render  (pc_normals env): python experiments/sam_layer_masks.py render  --las D:/Katarina/pc/lego_normals.las --eval_dir D:/Katarina/lego_normals_eval --out D:/Katarina/sam_test/lego
  analyze (sam2 env):       python experiments/sam_layer_masks.py analyze --eval_dir D:/Katarina/lego_normals_eval --out D:/Katarina/sam_test/lego --checkpoint D:/Katarina/sam_test/checkpoints/sam2.1_hiera_large.pt

Variants (each only changes the alpha of *gap-filled* pixels; pixels with points keep alpha 1):
  original    composite.wgsl as is (checked against the PNG the renderer wrote)
  points_only no gap filling at all - lower bound, shows how much the filling matters
  morph_r     mask = morphological closing of the layer's point pixels with a disk of radius r
              (non-learned control: SAM2 is only worth integrating if it beats this)
  sam_auto    union of SAM2 automatic masks that are mostly covered by the layer's points
  sam_box     one SAM2 mask prompted with the bounding box + sampled point pixels of the layer
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- render

def render(a):
    from gs_pipeline.evaluation import las_origin

    cfg = json.loads(Path(a.eval_dir, "eval.json").read_text())
    offset = np.array(cfg["lasOrigin"]) - las_origin(a.las) if "lasOrigin" in cfg else np.zeros(3)
    cams = [c for c in cfg["cameras"] if c.get("projection", "PERSPECTIVE") == "PERSPECTIVE"]
    poses = [{"eye": list(np.add(c["eye"], offset)), "target": list(np.add(c["target"], offset)),
              "fovDeg": c.get("fovDeg", 45), "radiusRatio": a.radius_ratio} for c in cams]

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "poses.json").write_text(json.dumps(poses, indent=2))
    (out / "cameras.json").write_text(json.dumps([c["id"] for c in cams]))
    # Same resolution ratio as the GT canvas, scaled down (a.scale) to keep the layer dumps small
    w, h = int(cfg["canvasWidth"] * a.scale), int(cfg["canvasHeight"] * a.scale)
    subprocess.run(["deno", "task", "capture", str(out), "--type=lookAt", f"--lasFile={Path(a.las).resolve()}",
                    f"--width={w}", f"--height={h}", f"--poses={out / 'poses.json'}", "--mode=POINTS",
                    "--pointSize=0.2", "--dumpLayers=1"], check=True, cwd=REPO_ROOT)


# ----------------------------------------------------------------------------- masks
# composite.wgsl re-implementation and SAM2 wrapper are shared with the pipeline
sys.path.insert(0, str(REPO_ROOT))
from gs_pipeline.layer_masks import (load_layers, layer_alphas, composite, to_uint8,  # noqa: E402
                                     layer_preview, disk, Sam)


def morph_mask(has_data, r):
    from scipy.ndimage import binary_closing, binary_fill_holes
    return binary_fill_holes(binary_closing(has_data, structure=disk(r), border_value=0))


# ----------------------------------------------------------------------------- metrics

def on_white(rgba):
    rgba = rgba.astype(np.float32) / 255 if rgba.dtype == np.uint8 else rgba
    return rgba[..., :3] * rgba[..., 3:4] + (1 - rgba[..., 3:4])


def load_gt(path, size):
    gt = Image.open(path).convert("RGBA").resize(size, Image.BOX)
    return np.asarray(gt)


def psnr(a, b, mask=None):
    se = ((a - b) ** 2).mean(-1)
    mse = se[mask].mean() if mask is not None else se.mean()
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def metrics(pred_rgba, gt_rgba, lpips_fn):
    from scipy.ndimage import binary_dilation
    from skimage.metrics import structural_similarity
    import torch
    pred, gt = on_white(pred_rgba), on_white(gt_rgba)
    obj = gt_rgba[..., 3] > 127
    band = binary_dilation(obj, structure=disk(15)) & ~binary_dilation(~obj, structure=disk(15))
    outside = ~binary_dilation(obj, structure=disk(3))
    pa = pred_rgba[..., 3].astype(np.float32) / 255 if pred_rgba.dtype == np.uint8 else pred_rgba[..., 3]
    t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].float() * 2 - 1
    return {
        "psnr": psnr(pred, gt),
        "psnr_edge_band": psnr(pred, gt, band),       # +-15 px around the GT silhouette, where halos live
        "ssim": float(structural_similarity(pred, gt, channel_axis=-1, data_range=1.0)),
        "lpips": float(lpips_fn(t(pred), t(gt)).item()),
        "spill": float(pa[outside].mean()),             # mean alpha > 3 px outside the GT object: halo
        "holes": float((pa[obj] < 0.5).mean()),         # GT object pixels left (mostly) empty
    }


# ----------------------------------------------------------------------------- analyze

def analyze(a):
    import lpips
    out = Path(a.out)
    gt_cfg = json.loads(Path(a.eval_dir, "eval.json").read_text())
    gt_by_id = {c["id"]: c["gt"] for c in gt_cfg["cameras"]}
    ids = json.loads((out / "cameras.json").read_text())
    stems = sorted((out / "layers").glob("*.json"))
    assert len(stems) == len(ids), f"{len(stems)} layer dumps for {len(ids)} cameras"

    sam = None if a.no_sam else Sam(a.checkpoint, a.sam_config, auto=True)
    lpips_fn = lpips.LPIPS(net="alex", verbose=False)
    variants_dir = out / "variants"
    variants_dir.mkdir(exist_ok=True)
    results = {}

    for cam_id, meta_path in zip(ids, stems):
        data, meta = load_layers(str(meta_path)[:-len(".json")])
        L, H, W, _ = data.shape
        alphas = layer_alphas(data, meta["depths"], meta["radiusRatio"])
        has_data = data[..., 5] > 0.01

        # 1. The numpy composite must reproduce the renderer's PNG, otherwise the comparison is meaningless
        rendered = np.asarray(Image.open(out / "images" / meta["image"]).convert("RGBA"))
        ours = to_uint8(composite(data, alphas))
        diff = np.abs(ours.astype(int) - rendered.astype(int))
        print(f"[{cam_id}] {L} layers, {W}x{H}; numpy vs renderer: max diff {diff.max()}, "
              f"pixels off by >1: {(diff.max(-1) > 1).mean():.5f}", flush=True)

        masks = {"points_only": has_data}
        for r in a.morph_radii:
            masks[f"morph_{r}"] = np.stack([morph_mask(has_data[i], r) for i in range(L)])
        if sam is not None:
            auto, box, counts = [], [], []
            for i in range(L):
                if not has_data[i].any():
                    auto.append(has_data[i]); box.append(has_data[i]); continue
                img = layer_preview(data[i], alphas[i])
                m, n = sam.auto(img, has_data[i]); auto.append(m); counts.append(n)
                box.append(sam.box(img, has_data[i]))
                Image.fromarray(img).save(variants_dir / f"{cam_id}_layer{i:02d}_input.png")
                Image.fromarray((m * 255).astype(np.uint8)).save(variants_dir / f"{cam_id}_layer{i:02d}_sam_auto.png")
            masks["sam_auto"], masks["sam_box"] = np.stack(auto), np.stack(box)
            print(f"[{cam_id}] SAM2 auto masks per layer: {counts}", flush=True)

        gt = load_gt(Path(a.eval_dir, gt_by_id[cam_id]), (W, H))
        results[cam_id] = {"original": metrics(rendered, gt, lpips_fn)}
        panels = [gt, rendered]
        for name, m in masks.items():
            al = np.where(has_data, 1.0, alphas * m).astype(np.float32)
            img = to_uint8(composite(data, al))
            Image.fromarray(img).save(variants_dir / f"{cam_id}_{name}.png")
            results[cam_id][name] = metrics(img, gt, lpips_fn)
            panels.append(img)
        Image.fromarray((on_white(np.concatenate(panels, 1)) * 255).astype(np.uint8)).save(
            variants_dir / f"{cam_id}_panel.png")

    names = list(next(iter(results.values())).keys())
    keys = list(next(iter(next(iter(results.values())).values())).keys())
    mean = {n: {k: float(np.mean([results[c][n][k] for c in results])) for k in keys} for n in names}
    (out / "results.json").write_text(json.dumps({"per_camera": results, "mean": mean}, indent=2))
    print(f"\nmean over {len(results)} cameras (panel order: GT, original, " + ", ".join(names[1:]) + ")")
    print(f"{'variant':12s} " + " ".join(f"{k:>15s}" for k in keys))
    for n in names:
        print(f"{n:12s} " + " ".join(f"{mean[n][k]:15.4f}" for k in keys))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--las", required=True)
    r.add_argument("--eval_dir", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--scale", type=float, default=0.5, help="render at this fraction of the GT canvas size")
    r.add_argument("--radius_ratio", type=float, default=1.0, help="as used for the base dataset views")
    an = sub.add_parser("analyze")
    an.add_argument("--eval_dir", required=True)
    an.add_argument("--out", required=True)
    an.add_argument("--checkpoint", default="D:/Katarina/sam_test/checkpoints/sam2.1_hiera_large.pt")
    an.add_argument("--sam_config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    an.add_argument("--morph_radii", type=int, nargs="*", default=[3, 6, 12])
    an.add_argument("--no_sam", action="store_true")
    a = p.parse_args()
    render(a) if a.cmd == "render" else analyze(a)


if __name__ == "__main__":
    main()
