"""Scene masks for 360 panorama eval cameras: mask out sky and everything outside the point cloud (e.g. buildings
the cloud cuts off), but keep holes inside the scene (e.g. on facades), so a method is still penalised for them.

What is "in the point cloud" is decided by the point cloud itself, not by Gaussian renders: trained models put
large blurry Gaussians into the sky and empty street space (alpha ~1 there in every run), so their alpha cannot
tell sky from scene. The LAS points are projected into the panorama with the same frame and camera as
render_views.py / render_equirect.render_panorama (x, las_z, -las_y, centred like read_point_cloud; yaw +
rotationFixDeg; lasOrigin offset if the config has one), so the mask lines up pixel for pixel with the renders.

  1. coverage = pixels hit by at least --min_points points, closed with a 3 px square (solid surfaces)
  2. opening with a --thin px square removes wires, poles and other thin structures that would otherwise reach
     into the sky, then blobs smaller than --min_blob of the image (stray points) are dropped
  3. in every row, uncovered runs of at most --max_gap px with covered pixels on both sides in the same row are
     filled: a hole in a facade that reaches the roofline (scan shadow behind flags or trees) would otherwise cut
     a strip out of the building. Sky above a roofline has no covered pixel beside it, so it stays open; sky
     between two tree canopies closer than --max_gap is counted as scene (geometry cannot tell it from a hole).
  4. outside = everything above the topmost covered pixel of each column (sky, or beyond the cloud: looking down
     a street, the cloud's ground ends at some row and everything above it is outside), plus every uncovered
     region connected to that through an opening at least --wide px wide (e.g. a building the cloud cuts off,
     under an overhanging tree canopy). Uncovered regions that are enclosed, or reachable only through a narrow
     gap, are holes in the scene and are kept.
  5. the scene is grown by --grow px, so the soft silhouette border of the renders still counts.

Writes <eval_dir>/<gt stem without _orig>_scene_mask.png at the eval resolution (white = keep, same convention as
the other masks, named after the ground truth like s1_mask.png, because ljubljana_3 swaps camera ids and files)
and a review image <review_dir>/<model>_<id>.jpg (ground truth; red = masked by the scene mask, blue = existing
masks). eval.json is not changed.

python scripts/make_scene_masks.py ljubljana_1 ljubljana_2 ljubljana_3
"""
import argparse
import json
import math
from pathlib import Path

import laspy
import numpy as np
from PIL import Image
from scipy import ndimage


def load_points(las_file):
    """Point positions in the pipeline frame (gs_pipeline/dataset.py read_point_cloud) and the LAS origin
    (gs_pipeline/evaluation.py las_origin, for the lasOrigin offset)."""
    las = laspy.read(las_file)
    x, y, z = np.asarray(las.x), np.asarray(las.z), -np.asarray(las.y)
    origin = np.array([(x.min() + x.max()) / 2, y.min(), (z.min() + z.max()) / 2])
    xyz = np.column_stack((x - origin[0], y - origin[1], z - origin[2])).astype(np.float32)
    return xyz, origin


def camera_frame(yaw_deg, rotation_fix_deg):
    # As render_equirect.render_panorama (and rotate_frame there)
    up = np.array([0., 1., 0.])
    yaw = math.radians(yaw_deg)
    fwd = np.array([math.sin(yaw), 0., -math.cos(yaw)])
    right = np.cross(fwd, up)
    w = np.radians(np.asarray(rotation_fix_deg, dtype=np.float64))
    angle = np.linalg.norm(w)
    if angle > 0:
        k = w / angle
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K
        fwd, right, up = R @ np.stack([fwd, right, up])
    return fwd, right, up


def point_hits(xyz, eye, frame, w, h, chunk=5_000_000):
    """Number of points per pixel of a w x h equirectangular panorama at eye. Inverse of the mapping in
    render_panorama: d = cos(lat) cos(lon) fwd + cos(lat) sin(lon) right + sin(lat) up."""
    fwd, right, up = (v.astype(np.float32) for v in frame)
    counts = np.zeros(h * w, np.int64)
    for i in range(0, len(xyz), chunk):
        d = xyz[i:i + chunk] - eye.astype(np.float32)
        n = np.linalg.norm(d, axis=1)
        ok = n > 1e-3
        d, n = d[ok], n[ok]
        lat = np.arcsin(np.clip(d @ up / n, -1, 1))
        lon = np.arctan2(d @ right, d @ fwd)
        col = np.clip(((lon + np.pi) / (2 * np.pi) * w).astype(np.int64), 0, w - 1)
        row = np.clip(((np.pi / 2 - lat) / np.pi * h).astype(np.int64), 0, h - 1)
        counts += np.bincount(row * w + col, minlength=h * w)
    return counts.reshape(h, w)


def wrap_morph(op, mask, size):
    """Binary morphology that wraps around horizontally (360°) but not vertically."""
    pad = size
    padded = np.concatenate([mask[:, -pad:], mask, mask[:, :pad]], 1)
    return op(padded, np.ones((size, size), bool))[:, pad:-pad]


def fill_row_gaps(covered, max_gap):
    """In every row, fill uncovered runs of at most max_gap px that have covered pixels on both sides in that
    same row (wrapping around 360°). A facade hole has facade left and right of it on every row down from the
    roof, so it is filled; sky above a roofline or above tree tops has no covered pixel beside it, so it is not."""
    out = covered.copy()
    w = covered.shape[1]
    for r in np.flatnonzero(covered.any(1)):
        cols = np.flatnonzero(covered[r])
        gaps = np.diff(np.append(cols, cols[0] + w)) - 1      # uncovered px after each covered px, last wraps
        for c, g in zip(cols, gaps):
            if 0 < g <= max_gap:
                out[r, (c + 1 + np.arange(g)) % w] = True
    return out


def scene_mask(hits, a):
    h, w = hits.shape
    covered = hits >= a.min_points
    covered = wrap_morph(ndimage.binary_closing, covered, 3)
    covered = wrap_morph(ndimage.binary_opening, covered, a.thin)
    labels, n = ndimage.label(covered)
    if n:
        sizes = ndimage.sum(covered, labels, range(1, n + 1))
        covered = np.isin(labels, 1 + np.flatnonzero(sizes >= a.min_blob * h * w))
    covered = fill_row_gaps(covered, a.max_gap)
    top = np.where(covered.any(0), covered.argmax(0), h)        # first covered row per column (h: none)
    above = np.arange(h)[:, None] < top[None, :]                 # surely sky / outside the cloud
    # Everything uncovered that is connected to that through an opening at least --wide px wide, e.g. a cut-off
    # building under an overhanging tree canopy. A scan shadow on a facade that touches the sky only through a
    # narrow gap (between the building's end and a tree) stays a hole. Three copies side by side, so connections
    # across the 360° seam are followed too.
    passable = wrap_morph(ndimage.binary_opening, ~covered, a.wide) | above
    tiled = ndimage.binary_propagation(np.tile(above, 3), mask=np.tile(passable, 3))
    outside = tiled[:, w:2 * w] | above
    scene = wrap_morph(ndimage.binary_dilation, ~outside, 2 * a.grow + 1)   # soft silhouette borders count
    return scene, covered


def load_mask(path, size):
    return np.asarray(Image.open(path).convert("L").resize(size, Image.BILINEAR)) > 127


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--work_root", type=Path, default=Path("D:/Katarina"))
    p.add_argument("--las_dir", type=Path, help="default <work_root>/pc")
    p.add_argument("--review_dir", type=Path, help="default <work_root>/scene_mask_review")
    p.add_argument("--min_points", type=int, default=1)
    p.add_argument("--thin", type=int, default=5, help="px at eval resolution, structures thinner than this go")
    p.add_argument("--min_blob", type=float, default=2e-4, help="share of the image")
    p.add_argument("--max_gap", type=int, default=100,
                   help="px at eval resolution (2048 wide: 100 px = 17.6°), see fill_row_gaps")
    p.add_argument("--wide", type=int, default=41,
                   help="px, uncovered regions count as outside only if connected to the sky through an opening "
                        "at least this wide (2048 wide: 41 px = 7°)")
    p.add_argument("--grow", type=int, default=4, help="px the upper edge is moved up")
    a = p.parse_args()
    las_dir = a.las_dir or a.work_root / "pc"
    review_dir = a.review_dir or a.work_root / "scene_mask_review"
    review_dir.mkdir(parents=True, exist_ok=True)

    for model in a.models:
        ev = a.work_root / f"{model}_normals_eval"
        cfg = json.loads((ev / "eval.json").read_text())
        cams = [c for c in cfg["cameras"] if c.get("projection") == "SPHERICAL"]
        if not cams:
            continue
        xyz, origin = load_points(las_dir / f"{model}_normals.las")
        offset = np.array(cfg["lasOrigin"]) - origin if "lasOrigin" in cfg else np.zeros(3)
        print(f"{model}: {len(xyz):,} points")
        for cam in cams:
            gt_img = Image.open(ev / cam["gt"])
            w, h = gt_img.size
            if "evalWidth" in cfg:   # as render_views.py
                w, h = cfg["evalWidth"], round(h * cfg["evalWidth"] / w)
            frame = camera_frame(cam.get("yawDeg", 0.0), cam.get("rotationFixDeg", (0.0, 0.0, 0.0)))
            hits = point_hits(xyz, np.add(cam["eye"], offset), frame, w, h)
            mask, covered = scene_mask(hits, a)
            name = Path(cam["gt"]).stem.removesuffix("_orig") + "_scene_mask.png"
            Image.fromarray((mask * 255).astype(np.uint8)).save(ev / name)

            old = np.ones(mask.shape, bool)
            for m in (cfg.get("mask"), cam.get("mask")):
                if m:
                    old &= load_mask(ev / m, (w, h))
            gt = np.asarray(gt_img.convert("RGB").resize((w, h)), np.float32) / 255
            tint = np.where((~old)[..., None], [0.1, 0.2, 0.9], np.where((~mask)[..., None], [0.9, 0.1, 0.1], gt))
            review = np.where((mask & old)[..., None], gt, gt * 0.45 + tint * 0.55)
            Image.fromarray((review * 255).astype(np.uint8)).save(review_dir / f"{model}_{cam['id']}.jpg", quality=85)
            Image.fromarray((np.minimum(hits, 1) * 255).astype(np.uint8)).save(review_dir / f"{model}_{cam['id']}_hits.png")
            kept = mask & old
            print(f"  {cam['id']} ({cam['gt']}) -> {ev / name}: existing masks keep {old.mean():.0%}, "
                  f"with scene mask {kept.mean():.0%}")


if __name__ == "__main__":
    main()
