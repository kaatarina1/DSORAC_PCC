"""Multi-scale evaluation of a LOD tile model against the orthophoto.

The tile is viewed top-down (orthographic) at several scales, from the whole tile in one image down to
125 m patches at the orthophoto's resolution. Every patch is rendered in each LOD mode (blend, finest, cut k)
and compared with two references of the same footprint and pixel size:

* ortho: the orthophoto (independent real image), area-averaged (box filter) to the patch's pixel size;
* lidar: a top-down raster of the LiDAR points the model was trained on (highest point per orthophoto
  pixel, area-averaged the same way, empty pixels excluded).

lidar vs ortho is also reported: it is the ceiling of what the point colours can reach against the orthophoto.

For an orthographic view the blend sees the effective distance d = f_ref * (metres per pixel), so the scales
map to the LOD radii (f_ref ~ 618: level radii 760 / 380 / 190 / 95 m <-> 1.23 / 0.61 / 0.31 / 0.15 m per px).

Per scale and mode it reports PSNR / SSIM / LPIPS against both references, the Gaussians drawn inside the patch,
the LiDAR points in the patch and bpp = bits per input point of the drawn Gaussians, stored uncompressed as
float32 (gaussian_bytes(sh) floats per Gaussian, as in evaluation.compression_ratio; the tree indices are not
counted).

python -m experiments.lod_ortho_scales D:/Katarina/GKOT_394_88_tiles/output/GKOT_394_88_lod_sh3 --ortho D:/Katarina/POF_394_88.tif
Results: <model>/ortho_scales/{results.json, summary.csv, ortho_scales.png, examples/}
"""
import sys
import csv
import json
import math
import argparse
from pathlib import Path

import laspy
import numpy as np
import torch
import lpips
from PIL import Image

from gs_pipeline.config import GS_UTILS
from gs_pipeline.gs_runner import run_in_gs_env
from gs_pipeline.evaluation import gaussian_bytes

sys.path.insert(0, str(GS_UTILS))
from eval_panoramas import compute_metrics   # noqa: E402

Image.MAX_IMAGE_PIXELS = None
F_REF = 512 / (2 * math.tan(math.radians(45) / 2))

# (patch side in m, image width in px): metres per pixel from ~2 (pure level 0) down to the orthophoto's 0.16
SCALES = [(1000, 512), (1000, 1024), (707, 1024), (500, 1024), (354, 1024), (250, 1024), (177, 1024), (125, 781)]


def read_ortho(path):
    im = Image.open(path)
    tp, ps = im.tag_v2[33922], im.tag_v2[33550]   # GeoTIFF tie point (upper-left corner) and pixel size
    return im.convert("RGB"), float(tp[3]), float(tp[4]), float(ps[0])


def crop(img, box, size):
    """Area average (box filter) of the region box = (left, upper, right, lower) in pixels to size."""
    return img.resize(size, Image.BOX, box=box)


def lidar_raster(las_path, origin, e0, n1, gsd, shape):
    """Colour of the highest point per orthophoto pixel and a coverage mask, north up."""
    las = laspy.read(las_path)
    e = np.asarray(las.x) + origin[0]
    n = np.asarray(las.y) + origin[1]
    z = np.asarray(las.z)
    col = np.floor((e - e0) / gsd).astype(np.int64)
    row = np.floor((n1 - n) / gsd).astype(np.int64)
    ok = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    cell = row[ok] * shape[1] + col[ok]
    rgb = np.stack([np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue)], -1)[ok].astype(np.float32)
    rgb /= 65535.0 if rgb.max() > 255 else 255.0
    order = np.lexsort((z[ok], cell))                 # by cell, then height ascending
    last = np.r_[cell[order][1:] != cell[order][:-1], True]
    top = order[last]
    img = np.zeros((shape[0] * shape[1], 3), np.float32)
    mask = np.zeros(shape[0] * shape[1], np.float32)
    img[cell[top]] = rgb[top]
    mask[cell[top]] = 1
    return img.reshape(*shape, 3), mask.reshape(shape), (e, n)


def area_average(arr, box, size):
    return np.asarray(Image.fromarray(arr.astype(np.float32), "F").resize(size, Image.BOX, box=box), np.float32)


def raster_patch(img, mask, box, size):
    m = area_average(mask, box, size)
    rgb = np.stack([area_average(img[..., c] * mask, box, size) for c in range(3)], -1)
    return np.where(m[..., None] > 0, rgb / np.maximum(m, 1e-6)[..., None], 0), m


DIHEDRAL = {
    "identity": lambda a: a, "flip_ud": lambda a: a[::-1], "flip_lr": lambda a: a[:, ::-1],
    "rot180": lambda a: a[::-1, ::-1], "transpose": lambda a: a.transpose(1, 0, 2),
    "rot90": lambda a: np.rot90(a, 1), "rot270": lambda a: np.rot90(a, 3),
    "anti_transpose": lambda a: np.rot90(a, 2).transpose(1, 0, 2),
}


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), np.float32) / 255


def make_patches(lo, hi, max_patches, rng):
    span = hi - lo
    patches = []
    for side, width in SCALES:
        n = max(1, math.ceil(span / side - 1e-6))
        starts = np.linspace(lo, hi - side, n) if n > 1 else [lo + (span - side) / 2]
        grid = [(e, s) for e in starts for s in starts]
        if len(grid) > max_patches:
            grid = [grid[i] for i in sorted(rng.choice(len(grid), max_patches, replace=False))]
        for k, (e_lo, n_lo) in enumerate(grid):
            patches.append({"id": f"s{side}_w{width}_{k:02d}", "side": side, "width": width, "height": width,
                            "e0": float(e_lo), "e1": float(e_lo + side), "n0": float(n_lo), "n1": float(n_lo + side)})
    return patches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="tile LOD model dir (lod_state.pth + lod.json from tile_lod_pipeline.py)")
    ap.add_argument("--ortho", required=True, help="orthophoto GeoTIFF of the tile")
    ap.add_argument("--out", help="default <model>/ortho_scales")
    ap.add_argument("--modes", nargs="+", default=None, help="default: blend finest 0 .. L-1")
    ap.add_argument("--max_patches", type=int, default=16, help="patches per scale (random subset of the grid)")
    ap.add_argument("--margin", type=float, default=0.0, help="metres kept free at the tile border")
    ap.add_argument("--sh_degree", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_examples", type=int, default=2, help="patches per scale saved side by side")
    a = ap.parse_args()

    model = Path(a.model)
    info = json.loads((model / "lod.json").read_text())
    out = Path(a.out or model / "ortho_scales")
    (out / "gt").mkdir(parents=True, exist_ok=True)
    n_levels = len(info["radii"])
    modes = a.modes or ["blend", "finest", *range(n_levels)]
    modes = [m if m in ("blend", "finest") else int(m) for m in modes]
    origin, frame = info["origin"], info["frame"]

    ortho, oe0, on1, gsd = read_ortho(a.ortho)
    ow, oh = ortho.size
    # common extent in local coordinates (LAS is shifted by origin), squared
    las_hdr = laspy.open(info["las"]).header
    lo = max(las_hdr.mins[0], las_hdr.mins[1], oe0 - origin[0], on1 - oh * gsd - origin[1]) + a.margin
    hi = min(las_hdr.maxs[0], las_hdr.maxs[1], oe0 + ow * gsd - origin[0], on1 - origin[1]) - a.margin
    lo, hi = round(lo), round(hi)   # LAS bounds are a few mm inside the tile
    print(f"orthophoto {ow}x{oh} at {gsd} m, common extent {lo}..{hi} m (local), modes {modes}")

    patches = make_patches(lo, hi, a.max_patches, np.random.default_rng(a.seed))
    print(f"{len(patches)} patches in {len(SCALES)} scales")

    # references
    print("rasterising the LiDAR points ...")
    l_img, l_mask, (pe, pn) = lidar_raster(info["las"], origin, oe0, on1, gsd, (oh, ow))
    for p in patches:
        e0, e1 = p["e0"] + origin[0], p["e1"] + origin[0]
        n0, n1 = p["n0"] + origin[1], p["n1"] + origin[1]
        box = ((e0 - oe0) / gsd, (on1 - n1) / gsd, (e1 - oe0) / gsd, (on1 - n0) / gsd)
        p["box"] = (max(box[0], 0), max(box[1], 0), min(box[2], ow), min(box[3], oh))
        size = (p["width"], p["height"])
        crop(ortho, p["box"], size).save(out / "gt" / f"ortho_{p['id']}.png")
        rgb, m = raster_patch(l_img, l_mask, p["box"], size)
        np.savez_compressed(out / "gt" / f"lidar_{p['id']}.npz", rgb=rgb.astype(np.float16), mask=m.astype(np.float16))
        p["points"] = int(((pe >= e0) & (pe < e1) & (pn >= n0) & (pn < n1)).sum())
        p["gsd"] = p["side"] / p["width"]
        # model frame: x = E - cx, z = -(N - cy) (local coordinates)
        p["x0"], p["x1"] = p["e0"] - frame["cx"], p["e1"] - frame["cx"]
        p["z0"], p["z1"] = -(p["n1"] - frame["cy"]), -(p["n0"] - frame["cy"])
    del l_img, l_mask, pe, pn

    # renders
    spec = {"model": str(model), "out": str(out / "renders"), "modes": modes, "sh_degree": a.sh_degree,
            "patches": [{k: p[k] for k in ("id", "x0", "x1", "z0", "z1", "width", "height")} for p in patches]}
    (out / "spec.json").write_text(json.dumps(spec, indent=1))
    if not (out / "renders" / "counts.json").exists():
        run_in_gs_env(GS_UTILS / "lod_ortho_render.py", out / "spec.json")
    counts = json.loads((out / "renders" / "counts.json").read_text())

    # orientation of the render relative to the north-up orthophoto, from the whole-tile patch
    ref = patches[0]
    gt0 = load_rgb(out / "gt" / f"ortho_{ref['id']}.png")
    r0 = load_rgb(out / "renders" / str(modes[0]) / f"{ref['id']}.png")
    mse = {k: float(((f(r0) - gt0) ** 2).mean()) for k, f in DIHEDRAL.items()}
    orient = min(mse, key=mse.get)
    print("orientation MSE vs orthophoto: " + ", ".join(f"{k} {v:.4f}" for k, v in sorted(mse.items(), key=lambda kv: kv[1])))
    print(f"using '{orient}'")
    fix = DIHEDRAL[orient]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lp = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device)
    floats = gaussian_bytes(a.sh_degree)
    rows = []
    for p in patches:
        gt_o = load_rgb(out / "gt" / f"ortho_{p['id']}.png")
        lz = np.load(out / "gt" / f"lidar_{p['id']}.npz")
        gt_l, cov = lz["rgb"].astype(np.float32), lz["mask"].astype(np.float32)
        ones = np.ones(gt_o.shape[:2], np.float32)
        ceiling = compute_metrics(gt_l, gt_o * (cov > 0)[..., None], cov, lp, device)
        for mode in modes:
            rend = np.ascontiguousarray(fix(load_rgb(out / "renders" / str(mode) / f"{p['id']}.png")))
            c = counts[str(mode)][p["id"]]
            vs_o = compute_metrics(rend, gt_o, ones, lp, device)
            vs_l = compute_metrics(rend * (cov > 0)[..., None], gt_l, cov, lp, device)
            rows.append({"id": p["id"], "side": p["side"], "width": p["width"], "gsd": p["gsd"],
                         "d_eff": F_REF * p["gsd"], "mode": str(mode), "points": p["points"],
                         "gaussians": c["in_patch"], "gaussians_drawn_total": c["drawn"],
                         "per_level": c["in_patch_per_level"],
                         "bpp": c["in_patch"] * floats * 32 / max(p["points"], 1),
                         **{f"{k}_ortho": v for k, v in vs_o.items() if k != "valid"},
                         **{f"{k}_lidar": v for k, v in vs_l.items() if k != "valid"},
                         **{f"{k}_ceiling": v for k, v in ceiling.items() if k != "valid"},
                         "lidar_coverage": ceiling["valid"]})
        print(f"{p['id']}: " + "  ".join(f"{r['mode']} {r['PSNR_ortho']:.2f}" for r in rows[-len(modes):]))

    # aggregate per scale and mode
    summary = []
    for side, width in SCALES:
        for mode in map(str, modes):
            rs = [r for r in rows if r["side"] == side and r["width"] == width and r["mode"] == mode]
            if not rs:
                continue
            mean = lambda k: float(np.mean([r[k] for r in rs]))
            pts, gs = sum(r["points"] for r in rs), sum(r["gaussians"] for r in rs)
            summary.append({"side": side, "width": width, "gsd": side / width, "d_eff": F_REF * side / width,
                            "mode": mode, "patches": len(rs), "points": pts / len(rs), "gaussians": gs / len(rs),
                            "bpp": gs * floats * 32 / max(pts, 1),
                            **{f"{m}_{ref}": mean(f"{m}_{ref}") for ref in ("ortho", "lidar", "ceiling")
                               for m in ("PSNR", "SSIM", "LPIPS")},
                            "lidar_coverage": mean("lidar_coverage")})

    (out / "results.json").write_text(json.dumps({"model": str(model), "ortho": a.ortho, "orientation": orient,
                                                  "f_ref": F_REF, "floats_per_gaussian": floats,
                                                  "summary": summary, "patches": rows}, indent=1))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    print(f"\n{'side':>5} {'px':>5} {'m/px':>5} {'d_eff':>6} {'mode':>6} {'points':>9} {'Gauss':>9} {'bpp':>7}"
          f" | {'PSNR':>6} {'SSIM':>6} {'LPIPS':>6} (ortho) | {'PSNR':>6} {'SSIM':>6} {'LPIPS':>6} (lidar)"
          f" | {'PSNR':>6} (lidar vs ortho)")
    for s in summary:
        print(f"{s['side']:>5} {s['width']:>5} {s['gsd']:>5.2f} {s['d_eff']:>6.0f} {s['mode']:>6} {s['points']:>9.0f}"
              f" {s['gaussians']:>9.0f} {s['bpp']:>7.1f} | {s['PSNR_ortho']:>6.2f} {s['SSIM_ortho']:>6.3f}"
              f" {s['LPIPS_ortho']:>6.3f}         | {s['PSNR_lidar']:>6.2f} {s['SSIM_lidar']:>6.3f}"
              f" {s['LPIPS_lidar']:>6.3f}         | {s['PSNR_ceiling']:>6.2f}")

    plot(summary, modes, out / "ortho_scales.png")
    save_examples(patches, modes, out, fix, a.n_examples)
    print(f"\nresults in {out}")


def plot(summary, modes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"blend": "#1f77b4", "finest": "#d62728"}
    level_cols = ["#9edae5", "#6baed6", "#3182bd", "#08519c", "#08306b"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    for mode in map(str, modes):
        rs = sorted((s for s in summary if s["mode"] == mode), key=lambda s: s["gsd"])
        x = [s["gsd"] for s in rs]
        style = dict(color=colors.get(mode, level_cols[int(mode) % len(level_cols)] if mode.isdigit() else "gray"),
                     lw=2.5 if mode in colors else 1.2, ls="-" if mode in colors else "--", marker="o", ms=4,
                     label=mode if mode in colors else f"cut {mode}")
        axes[0].plot(x, [s["PSNR_ortho"] for s in rs], **style)
        axes[1].plot(x, [s["LPIPS_ortho"] for s in rs], **style)
        axes[2].plot(x, [s["PSNR_lidar"] for s in rs], **style)
        axes[3].plot(x, [s["gaussians"] for s in rs], **style)
    ceil = sorted({(s["gsd"], s["PSNR_ceiling"]) for s in summary if s["mode"] == str(modes[0])})
    axes[0].plot(*zip(*ceil), color="black", lw=1, ls=":", label="LiDAR raster (ceiling)")
    titles = ["PSNR vs orthophoto (dB)", "LPIPS vs orthophoto", "PSNR vs LiDAR raster (dB)", "Gaussians in patch"]
    for ax, t in zip(axes, titles):
        ax.set_xscale("log")
        ax.set_xlabel("metres per pixel (zoomed out →)")
        ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.25)
    axes[3].set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def save_examples(patches, modes, out, fix, n):
    """Orthophoto | LiDAR raster | blend | finest, side by side, for the first n patches of each scale."""
    ex = out / "examples"
    ex.mkdir(exist_ok=True)
    by_scale = {}
    for p in patches:
        by_scale.setdefault((p["side"], p["width"]), []).append(p)
    for ps in by_scale.values():
        for p in ps[:n]:
            tiles = [load_rgb(out / "gt" / f"ortho_{p['id']}.png"), np.load(out / "gt" / f"lidar_{p['id']}.npz")["rgb"].astype(np.float32)]
            tiles += [fix(load_rgb(out / "renders" / m / f"{p['id']}.png")) for m in ("blend", "finest") if m in map(str, modes)]
            row = np.concatenate([np.pad(t, ((0, 0), (0, 8), (0, 0)), constant_values=1) for t in tiles], 1)
            Image.fromarray((row.clip(0, 1) * 255).round().astype(np.uint8)).save(ex / f"{p['id']}.jpg", quality=90)


if __name__ == "__main__":
    main()
