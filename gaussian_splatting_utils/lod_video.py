"""Fly-through video of a LOD model (lod_pipeline.py / tile_lod_pipeline.py output). Runs in the gaussian_splatting env.

The camera starts far above the scene (only the coarsest level is drawn), descends to the most detailed area, flies
low across the scene (near parts are drawn from the finest level, far parts from coarser ones, in the same image)
and climbs back out. The frame is split: left the LOD rendering as a viewer would show it, right the same view with
every Gaussian coloured by its level (blended Gaussians mix the colours, shaded by their own brightness). A HUD shows
the camera distance on a scale with the level radii and how many Gaussians the LOD draws compared to the finest level.

Everything uses lod_tree.blend_weights unchanged, with the focal length of the output resolution, so a frame shows
exactly what the LOD draws at that resolution (--preview renders smaller but keeps the LOD of the full resolution).

conda run -n gaussian_splatting --no-capture-output python gaussian_splatting_utils/lod_video.py \
    -m D:/Katarina/GKOT_394_88_tiles/output/GKOT_394_88_lod_sh3_ft40k --out D:/Katarina/video/lod_tile.mp4 \
    --subtitle "1 x 1 km aerial LiDAR tile, Ljubljana"
    --stills 0 10 20 30     only write PNGs of these seconds next to --out (quick check of the layout)
    --preview 0.5           render at half resolution (fast draft)
    --poi X Z [X2 Z2]       targets of the descent / low pass in the model frame (default: densest finest-level areas)
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter, maximum_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaussian-splatting"))
from gaussian_renderer import render  # noqa: E402
import lod_tree as lt  # noqa: E402
from render_views import make_perspective_camera  # noqa: E402

FPS = 30
BASE_SECONDS = 56.0                       # the timeline below is in these seconds, --seconds rescales it
LEVEL_HEX = ["#ffd166", "#f4845f", "#e0559a", "#6c7dff", "#2ec4b6", "#9b5de5", "#c5c5c5"]   # coarse -> fine
SKY_TOP, SKY_HORIZON = (10, 12, 17), (38, 44, 56)
INK, MUTED = (240, 241, 244), (160, 165, 175)

# (start, end, text) in BASE_SECONDS
CAPTIONS = [
    (8.0, 13.5, "Far away, a few large Gaussians of the coarsest level cover the whole scene"),
    (14.0, 20.0, "Coming closer, every parent fades smoothly into its children"),
    (20.5, 33.5, "Near and far in one image: finest level close to the camera, coarser levels in the distance"),
    (34.0, 43.5, "Each parent decides from its own distance, so there are no seams or popping"),
    (44.0, 51.5, "Moving away, the hierarchy collapses back to its coarse levels"),
]


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def font(size, bold=False):
    names = ["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(str(Path(os.environ.get("WINDIR", "C:/Windows"), "Fonts", name)), size)
        except OSError:
            pass
    return ImageFont.load_default()


def count_text(n):
    if n >= 1e6:
        return f"{n / 1e6:.2f} M"
    if n >= 1e3:
        return f"{n / 1e3:.0f} k"
    return str(int(n))


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def fade(t, start, end, ramp=0.6):
    """0 -> 1 -> 0 opacity of something shown from start to end."""
    return ease((t - start) / ramp) * ease((end - t) / ramp)


class VideoOut:
    """H.264 through Windows Media Foundation, mp4v as a fallback."""

    def __init__(self, path, size):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.w = cv2.VideoWriter(str(path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), FPS, size)
        if not self.w.isOpened():
            print("H.264 (Media Foundation) not available, writing mp4v", flush=True)
            self.w = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
        if not self.w.isOpened():
            raise RuntimeError(f"cannot open a video writer for {path} (is it open in a player?)")

    def write(self, rgb):
        self.w.write(np.ascontiguousarray(rgb[..., ::-1]))

    def close(self):
        self.w.release()


# ---------------------------------------------------------------- scene analysis and camera path

class Scene:
    """Ground height, height map and points of interest from the Gaussian centres (model frame, +Y up)."""

    def __init__(self, s, cell=10.0):
        xyz = s["xyz"].detach().cpu().numpy()
        leaf = (s["child_level"] < 0).cpu().numpy() & (s["opacity"].detach().cpu().numpy()[:, 0] > -2)
        self.xyz, self.leaf_xyz = xyz, xyz[leaf]
        lo, hi = np.percentile(xyz, 0.5, axis=0), np.percentile(xyz, 99.5, axis=0)
        self.lo, self.hi = lo, hi
        self.center = np.array([(lo[0] + hi[0]) / 2, float(np.median(xyz[:, 1])), (lo[2] + hi[2]) / 2])
        self.extent = float(max(hi[0] - lo[0], hi[2] - lo[2]))
        self.cell = cell
        nx, nz = int(np.ceil((hi[0] - lo[0]) / cell)) + 1, int(np.ceil((hi[2] - lo[2]) / cell)) + 1
        ix, iz = self._cells(xyz)
        ok = (ix >= 0) & (ix < nx) & (iz >= 0) & (iz < nz)
        hm = np.full((nx, nz), -np.inf)
        np.maximum.at(hm, (ix[ok], iz[ok]), np.minimum(xyz[ok, 1], hi[1]))
        hm[~np.isfinite(hm)] = lo[1]
        self.height = maximum_filter(hm, size=5)            # highest structure within ~2 cells
        jx, jz = self._cells(self.leaf_xyz)
        ok = (jx >= 0) & (jx < nx) & (jz >= 0) & (jz < nz)
        dens = np.zeros((nx, nz))
        np.add.at(dens, (jx[ok], jz[ok]), 1)
        k = max(1, int(round(40.0 / cell)))                 # density of finest Gaussians in ~40 m windows
        cs = np.pad(dens, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        win = np.zeros_like(dens)
        for i in range(nx):
            for j in range(nz):
                a, b = max(0, i - k), min(nx, i + k + 1)
                c, d = max(0, j - k), min(nz, j + k + 1)
                win[i, j] = cs[b, d] - cs[a, d] - cs[b, c] + cs[a, c]
        margin = int(round(0.15 * min(nx, nz)))            # keep the targets away from the scene border
        self.density = np.zeros_like(win)
        self.density[margin:nx - margin, margin:nz - margin] = win[margin:nx - margin, margin:nz - margin]

    def _cells(self, p):
        return (np.floor((p[:, 0] - self.lo[0]) / self.cell).astype(int),
                np.floor((p[:, 2] - self.lo[2]) / self.cell).astype(int))

    def cell_center(self, i, j):
        return np.array([self.lo[0] + (i + 0.5) * self.cell, self.lo[2] + (j + 0.5) * self.cell])

    def ground_at(self, xz, radius=30.0):
        d = np.hypot(self.xyz[:, 0] - xz[0], self.xyz[:, 2] - xz[1])
        near = self.xyz[d < radius, 1]
        return float(np.median(near)) if len(near) else float(self.center[1])

    def height_at(self, xz):
        i = int(np.clip((xz[0] - self.lo[0]) // self.cell, 0, self.height.shape[0] - 1))
        j = int(np.clip((xz[1] - self.lo[2]) // self.cell, 0, self.height.shape[1] - 1))
        return float(self.height[i, j])

    def pois(self, dist_range):
        d = self.density
        i, j = np.unravel_index(np.argmax(d), d.shape)
        p1 = self.cell_center(i, j)
        cc = np.stack(np.meshgrid(np.arange(d.shape[0]), np.arange(d.shape[1]), indexing="ij"), -1)
        centers = self.lo[[0, 2]] + (cc + 0.5) * self.cell
        r = np.linalg.norm(centers - p1, axis=-1)
        d2 = np.where((r >= dist_range[0]) & (r <= dist_range[1]), d, -1)
        i2, j2 = np.unravel_index(np.argmax(d2), d2.shape)
        return p1, self.cell_center(i2, j2)


def build_path(scene, radii_real, poi1, poi2, seconds, fps):
    """Keyframes (time, target xyz, log distance, yaw, pitch) interpolated with PCHIP (no overshoot)."""
    far = 1.35 * radii_real[0]                        # beyond the coarsest radius: only level 0 is drawn
    near = max(0.55 * radii_real[-1], 0.04 * scene.extent)
    t1 = np.array([poi1[0], scene.ground_at(poi1), poi1[1]])
    t2 = np.array([poi2[0], scene.ground_at(poi2), poi2[1]])
    mid = (t1 + t2) / 2
    c = scene.center
    v = t2 - t1
    fly = math.atan2(-v[0], -v[2])                    # yaw that looks from poi1 towards poi2
    deg = math.radians
    keys = [  # time, target, distance, yaw, pitch (degrees)
        (0.0, c, far * 1.05, fly - deg(150), 60),
        (7.0, c, far * 0.92, fly - deg(125), 57),
        (20.0, t1, near * 1.5, fly - deg(35), 36),
        (27.5, mid, near * 1.1, fly, 24),
        (35.0, t2, near * 1.3, fly + deg(30), 30),
        (41.0, t2, near * 2.6, fly + deg(70), 40),
        (52.0, c, far * 0.95, fly + deg(145), 60),
        (BASE_SECONDS, c, far * 1.05, fly + deg(160), 61),
    ]
    kt = np.array([k[0] for k in keys]) * seconds / BASE_SECONDS
    tgt = PchipInterpolator(kt, np.stack([k[1] for k in keys]), axis=0)
    logd = PchipInterpolator(kt, np.log([k[2] for k in keys]))
    yaw = PchipInterpolator(kt, [k[3] for k in keys])
    pitch = PchipInterpolator(kt, np.radians([k[4] for k in keys]))

    n = int(round(seconds * fps))
    ts = np.arange(n) / fps
    targets, d, y, p = tgt(ts), np.exp(logd(ts)), yaw(ts), pitch(ts)
    dirs = np.stack([np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)], -1)
    eyes = targets + d[:, None] * dirs
    # Keep the camera above the buildings: lift it smoothly where it would come too close to the tallest structure
    clearance = max(12.0, 0.25 * near)
    lift = np.array([max(0.0, scene.height_at(e[[0, 2]]) + clearance - e[1]) for e in eyes])
    lift = gaussian_filter1d(maximum_filter1d(lift, size=int(fps)), sigma=fps / 3)
    eyes[:, 1] += lift
    return ts, eyes, targets


# ---------------------------------------------------------------- overlay

class Hud:
    def __init__(self, W, H, n_levels, radii_real, n_finest, title, subtitle, clean=False):
        self.W, self.H, self.u = W, H, H / 1080.0
        self.n_levels, self.radii, self.n_finest = n_levels, radii_real, n_finest
        self.title, self.subtitle, self.clean = title, subtitle, clean
        self.colors = [hex_rgb(LEVEL_HEX[k % len(LEVEL_HEX)]) for k in range(n_levels)]
        u = self.u
        self.f_big = font(int(44 * u), bold=True)
        self.f_mid = font(int(26 * u), bold=True)
        self.f_txt = font(int(22 * u))
        self.f_small = font(int(18 * u))
        self.f_title = font(int(64 * u), bold=True)
        self.f_sub = font(int(30 * u))
        self.f_cap = font(int(30 * u))
        self.dmax, self.dmin = radii_real[0] * 2.2, radii_real[-1] * 0.35
        # bottom band: dark gradient so the text stays readable over bright terrain
        band_h = int(200 * u)
        a = np.zeros((H, W), np.float32)
        a[H - band_h:] = np.linspace(0, 0.82, band_h)[:, None] ** 0.8
        top_h = int(110 * u)
        a[:top_h] = np.maximum(a[:top_h], np.linspace(0.55, 0, top_h)[:, None])
        self.shade = a[..., None]

    def text(self, d, xy, s, f, fill=INK, anchor="la", alpha=1.0, shadow=True):
        fill = tuple(fill) + (int(255 * alpha),)
        if shadow:
            d.text((xy[0] + 2 * self.u, xy[1] + 2 * self.u), s, font=f, fill=(0, 0, 0, int(150 * alpha)), anchor=anchor)
        d.text(xy, s, font=f, fill=fill, anchor=anchor)

    def xpos(self, dist, x0, x1):
        a = (math.log(self.dmax) - math.log(np.clip(dist, self.dmin, self.dmax))) / (math.log(self.dmax) - math.log(self.dmin))
        return x0 + a * (x1 - x0)

    def draw(self, frame, t, seconds, dist, per_level, n_trans, split_x, hud_alpha, ms):
        W, H, u = self.W, self.H, self.u
        k_time = BASE_SECONDS / seconds
        tb = t * k_time                                        # time on the BASE_SECONDS timeline
        titles = [] if self.clean else [(0.3, 6.5, self.title, self.subtitle),
                                         (52.5, BASE_SECONDS + 1, "One model, every distance",
                                          "Coarse far away, fine up close, blended smoothly in between")]
        dim = max([fade(tb, st, en, ramp=0.9) for st, en, _, _ in titles] + [0.0])
        img = frame.astype(np.float32)
        img = img * (1 - self.shade * hud_alpha) * (1 - 0.6 * dim)
        im = Image.fromarray(img.clip(0, 255).astype(np.uint8)).convert("RGBA")
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        a = hud_alpha

        # split line and panel labels
        if split_x < W - 1:
            sa = min(1.0, (W - split_x) / (0.05 * W)) * a
            d.rectangle([split_x - int(1 * u), 0, split_x + int(1 * u), H], fill=(255, 255, 255, int(200 * sa)))
            self.text(d, (int(28 * u), int(26 * u)), "LOD rendering", self.f_mid, alpha=a)
            self.text(d, (split_x + int(28 * u), int(26 * u)), "Level of each Gaussian", self.f_mid, alpha=sa)
            x = split_x + int(28 * u)
            y = int(66 * u)
            for k, c in enumerate(self.colors):
                label = f"L{k}" + (" coarsest" if k == 0 else " finest" if k == self.n_levels - 1 else "")
                d.rounded_rectangle([x, y, x + int(20 * u), y + int(20 * u)], radius=int(4 * u), fill=c + (int(255 * sa),))
                self.text(d, (x + int(28 * u), y - int(2 * u)), label, self.f_small, alpha=sa)
                x += int(28 * u) + int(d.textlength(label, font=self.f_small)) + int(22 * u)

        # bottom left: camera distance
        y0 = H - int(150 * u)
        x = int(40 * u)
        self.text(d, (x, y0), "Camera distance", self.f_txt, MUTED, alpha=a)
        self.text(d, (x, y0 + int(28 * u)), f"{dist:,.0f} m".replace(",", " "), self.f_big, alpha=a)

        # middle: distance scale with the level radii (far left, near right)
        x0, x1 = int(330 * u), int(1060 * u)
        yb = y0 + int(52 * u)
        hb = int(14 * u)
        self.text(d, (x0, y0), "Which level a Gaussian at this distance comes from", self.f_txt, MUTED, alpha=a)
        steps = 160
        for i in range(steps):
            xa, xb = x0 + (x1 - x0) * i / steps, x0 + (x1 - x0) * (i + 1) / steps
            dd = math.exp(math.log(self.dmax) - (i + 0.5) / steps * (math.log(self.dmax) - math.log(self.dmin)))
            d.rectangle([xa, yb, xb + 1, yb + hb], fill=self.level_mix(dd) + (int(235 * a),))
        for k, r in enumerate(self.radii):
            xr = self.xpos(r, x0, x1)
            d.line([xr, yb - int(5 * u), xr, yb + hb + int(5 * u)], fill=(255, 255, 255, int(150 * a)), width=max(1, int(u)))
            self.text(d, (xr, yb + hb + int(10 * u)), f"{r:,.0f} m".replace(",", " "), self.f_small, MUTED, "ma", alpha=a)
        self.text(d, (x0, yb + hb + int(36 * u)), "far", self.f_small, MUTED, alpha=a)
        self.text(d, (x1, yb + hb + int(36 * u)), "near", self.f_small, MUTED, "ra", alpha=a)
        xm = self.xpos(dist, x0, x1)
        tri = [(xm, yb - int(4 * u)), (xm - int(10 * u), yb - int(20 * u)), (xm + int(10 * u), yb - int(20 * u))]
        d.polygon(tri, fill=(255, 255, 255, int(255 * a)))

        # right: Gaussians drawn vs finest level, stacked by level
        xr0, xr1 = int(1150 * u), W - int(40 * u)
        drawn = int(sum(per_level))
        self.text(d, (xr0, y0), "Gaussians drawn by the LOD", self.f_txt, MUTED, alpha=a)
        self.text(d, (xr0, y0 + int(28 * u)), count_text(drawn), self.f_big, alpha=a)
        wnum = d.textlength(count_text(drawn), font=self.f_big)
        ratio = self.n_finest / max(drawn, 1)
        self.text(d, (xr0 + wnum + int(18 * u), y0 + int(44 * u)),
                  f"of {count_text(self.n_finest)} in the finest level  ({ratio:.1f}x fewer)", self.f_txt, alpha=a)
        yb2 = yb + int(4 * u) + hb + int(10 * u)
        d.rounded_rectangle([xr0, yb2, xr1, yb2 + hb], radius=int(4 * u), fill=(255, 255, 255, int(40 * a)))
        xx = xr0
        for k, n in enumerate(per_level):
            wseg = (xr1 - xr0) * n / max(self.n_finest, 1)
            if wseg >= 1:
                d.rectangle([xx, yb2, xx + wseg, yb2 + hb], fill=self.colors[k] + (int(255 * a),))
            xx += wseg
        self.text(d, (xr0, yb2 + hb + int(10 * u)),
                  "   ".join(f"L{k} {count_text(n)}" for k, n in enumerate(per_level)) + f"     in transition {count_text(n_trans)}",
                  self.f_small, MUTED, alpha=a)

        # captions
        for start, end, cap in ([] if self.clean else CAPTIONS):
            ca = fade(tb, start, end) * a
            if ca > 0.01:
                tw = d.textlength(cap, font=self.f_cap)
                cx, cy = W / 2, H - int(250 * u)
                pad = int(16 * u)
                d.rounded_rectangle([cx - tw / 2 - pad, cy - int(8 * u), cx + tw / 2 + pad, cy + int(44 * u)],
                                    radius=int(10 * u), fill=(8, 10, 14, int(150 * ca)))
                self.text(d, (cx, cy), cap, self.f_cap, alpha=ca, anchor="ma", shadow=False)

        # title (start) and closing line (end)
        for start, end, big, small in titles:
            ta = fade(tb, start, end, ramp=0.9)
            if ta > 0.01:
                self.text(d, (W / 2, H * 0.40), big, self.f_title, alpha=ta, anchor="mm")
                self.text(d, (W / 2, H * 0.40 + int(70 * u)), small, self.f_sub, (215, 218, 225), alpha=ta, anchor="mm")
        return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))

    def level_mix(self, dist):
        """Colour of the deepest level a Gaussian at distance dist is (partly) drawn from, mixed in transitions."""
        r = self.radii
        c = np.array(self.colors[0], np.float32)
        for k in range(1, len(r)):
            x = (math.log(r[k - 1]) - math.log(dist)) / (math.log(r[k - 1]) - math.log(r[k]))
            tk = ease(x)
            c = (1 - tk) * c + tk * np.array(self.colors[k], np.float32)
        return tuple(int(v) for v in c)


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("-m", "--model_path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fov", type=float, default=45.0, help="vertical, degrees")
    p.add_argument("--seconds", type=float, default=BASE_SECONDS)
    p.add_argument("--preview", type=float, default=1.0, help="render scale (the LOD stays that of the full size)")
    p.add_argument("--stills", type=float, nargs="*", help="only write PNG frames at these seconds")
    p.add_argument("--poi", type=float, nargs="+", help="X Z [X2 Z2] of the descent / low pass targets (model frame)")
    p.add_argument("--title", default="Level of detail for 3D Gaussians")
    p.add_argument("--subtitle", default=None)
    p.add_argument("--no_split", action="store_true", help="LOD rendering only, no level-coloured half")
    p.add_argument("--clean", action="store_true",
                   help="no captions, no title / end card; split and HUD shown from the first to the last frame")
    p.add_argument("--bg", choices=["sky", "black"], default="sky", help="background behind the scene")
    a = p.parse_args()

    s = lt.load_state(Path(a.model_path, "lod_state.pth"))
    for k in lt.PARAMS:
        s[k] = s[k].detach()
    n_levels = len(s["radii"])
    fovy = math.radians(a.fov)
    lod_focal = a.height / (2 * math.tan(fovy / 2))
    radii_real = [r * lod_focal / s["focal_ref"] for r in s["radii"]]   # camera distance where each level is complete
    n_finest = int(lt.finest_mask(s).sum())
    print(f"{s['xyz'].shape[0]} Gaussians, {n_levels} levels, finest {n_finest}, radii at {a.height}p: "
          + " ".join(f"{r:.0f}" for r in radii_real), flush=True)

    scene = Scene(s)
    if a.poi and len(a.poi) >= 4:
        poi1, poi2 = np.array(a.poi[:2]), np.array(a.poi[2:4])
    else:
        auto1, auto2 = scene.pois((0.2 * scene.extent, 0.4 * scene.extent))
        poi1 = np.array(a.poi[:2]) if a.poi else auto1
        poi2 = auto2
    print(f"centre {scene.center.round(1)}, extent {scene.extent:.0f}, poi1 {poi1.round(1)}, poi2 {poi2.round(1)}", flush=True)
    ts, eyes, targets = build_path(scene, radii_real, poi1, poi2, a.seconds, FPS)

    W, H = a.width, a.height
    rw, rh = int(round(W * a.preview)), int(round(H * a.preview))
    pipe = lt.pipeline_params()
    black = torch.zeros(3, device="cuda")
    rgb_dc = (0.5 + lt.C0 * s["f_dc"][:, 0, :]).clamp(0, 1)
    lum = (0.299 * rgb_dc[:, 0] + 0.587 * rgb_dc[:, 1] + 0.114 * rgb_dc[:, 2])[:, None]
    pal = torch.tensor([hex_rgb(LEVEL_HEX[k % len(LEVEL_HEX)]) for k in range(n_levels)], device="cuda") / 255.0
    level_col = pal[s["level"]] * (0.6 + 0.55 * lum)
    level_col = level_col.clamp(0, 1)
    ones = torch.ones_like(rgb_dc)
    yy = torch.linspace(0, 1, rh, device="cuda")[:, None, None]
    sky = (torch.tensor(SKY_TOP, device="cuda") * (1 - yy) + torch.tensor(SKY_HORIZON, device="cuda") * yy) / 255.0
    sky = sky.expand(rh, rw, 3)
    if a.bg == "black":
        sky = torch.zeros_like(sky)

    title_sub = a.subtitle or f"{n_levels} levels, {count_text(s['xyz'].shape[0])} Gaussians in one hierarchy"
    hud = Hud(W, H, n_levels, radii_real, n_finest, a.title, title_sub, clean=a.clean)

    def split_at(t):
        if a.no_split:
            return W
        if a.clean:
            return W // 2
        tb = t * BASE_SECONDS / a.seconds
        frac = 1.0 - 0.5 * ease((tb - 5.5) / 3.0) + 0.5 * ease((tb - 52.0) / 3.0)
        return int(round(W * frac))

    def hud_alpha(t):
        if a.clean:
            return 1.0
        tb = t * BASE_SECONDS / a.seconds
        return ease((tb - 4.5) / 1.5) * (1 - ease((tb - 52.0) / 1.5))

    @torch.no_grad()
    def frame_at(i):
        t0 = time.perf_counter()
        view = make_perspective_camera(eyes[i], targets[i], rw, rh, fovy, znear=0.5, zfar=50 * radii_real[0])
        w = lt.blend_weights(s, view.camera_center, lod_focal)
        gm, idx = lt.view_model(s, w)
        alpha = render(view, gm, pipe, black, override_color=ones[idx])["render"][:1].permute(1, 2, 0)
        rgb = render(view, gm, pipe, black)["render"].permute(1, 2, 0)
        img = rgb + (1 - alpha) * sky
        sx = split_at(ts[i])
        if sx < W:
            lvl = render(view, gm, pipe, black, override_color=level_col[idx])["render"].permute(1, 2, 0)
            lvl = lvl + (1 - alpha) * sky
            sxr = int(round(sx * a.preview))
            img = torch.cat([img[:, :sxr], lvl[:, sxr:]], 1)
        frame = (img.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
        if (rw, rh) != (W, H):
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_LINEAR)
        lv = s["level"][idx]
        per_level = torch.bincount(lv, minlength=n_levels).tolist()
        wi = w[idx]
        n_trans = int(((wi > lt.EPS_W) & (wi < 0.999)).sum())
        dist = float(np.linalg.norm(eyes[i] - targets[i]))
        ms = (time.perf_counter() - t0) * 1000
        return hud.draw(frame, ts[i], a.seconds, dist, per_level, n_trans, sx, hud_alpha(ts[i]), ms)

    out = Path(a.out)
    if a.stills is not None:
        for sec in a.stills:
            i = int(np.clip(round(sec * FPS), 0, len(ts) - 1))
            path = out.with_name(f"{out.stem}_t{sec:05.1f}.png")
            cv2.imwrite(str(path), frame_at(i)[..., ::-1])
            print(f"wrote {path}", flush=True)
        return

    video = VideoOut(out, (W, H))
    t_start = time.time()
    try:
        for i in range(len(ts)):
            video.write(frame_at(i))
            if i % FPS == 0:
                el = time.time() - t_start
                print(f"frame {i}/{len(ts)}  {el:.0f} s elapsed, {el / (i + 1) * (len(ts) - i - 1):.0f} s left", flush=True)
    finally:
        video.close()
    meta = {"model": str(a.model_path), "seconds": a.seconds, "size": [W, H], "fov": a.fov, "poi": [poi1.tolist(), poi2.tolist()],
            "radii_real": radii_real, "n_finest": n_finest}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
