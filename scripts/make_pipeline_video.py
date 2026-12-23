"""Video of the pipeline for one run made with pipeline.py --save_viz, and a 2x2 video of three such videos.

One full 360 degree orbit around the scene over the whole video; the stages of the pipeline follow each other with
cross-fades while the camera keeps moving, so every change on screen comes from the pipeline, not from the camera:

  1 input point cloud + capture cameras         6 new views: high-error clusters, candidate / selected cameras
  2 initialization (Gaussians at iteration 1)   7 new Gaussians at uncovered high-error points
  3 training (iterations 500 ... 17000)         8 refinement loop (model after every round)
  4 per-point error (+ one view: GT/render/err)  9 final Gaussian representation
  5 pruning (removed Gaussians shown in red)
Stages that were off in the run (--no_new_views / --no_new_points) are left out and struck through in the step bar.

Gaussians are always rendered as they are (gaussian_splatting_utils/render_orbit.py in the gaussian_splatting env);
the point cloud stages use a small z-buffer point renderer on the GPU (this env). Both use the same pinhole camera
(look_at in gs_pipeline.optimization == look_rotation in render_equirect: x right, y down, z forward, up = +Y),
so the stages line up pixel for pixel.

python scripts/make_pipeline_video.py scene --model D:/Katarina/output/lego_normals_sh0_cr8_video \
       --las D:/Katarina/pc/lego_normals.las --name "Isolated object" --psnr full --out D:/Katarina/video/lego.mp4
python scripts/make_pipeline_video.py combine --work <three scene work folders> --out D:/Katarina/video/all.mp4
python scripts/make_pipeline_video.py error --model ... --las ... --name ... --out ...   (error overview orbit)

Intermediate frames go to --work (default: <out without .mp4>_work); the Gaussian renders there are reused when the
script is run again, so changing only the overlays is fast. Delete the folder to render everything again.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from gs_pipeline.config import GS_UTILS                                          # noqa: E402
from gs_pipeline.dataset import read_point_cloud                                 # noqa: E402
from gs_pipeline.evaluation import gaussian_bytes, point_count, read_gaussian_ply  # noqa: E402
from gs_pipeline.gs_runner import run_in_gs_env                                  # noqa: E402
from gs_pipeline.optimization import look_at                                     # noqa: E402

FPS = 30
W, H = 1280, 720
FOVY_DEG = 45                      # same vertical FOV as the captured views (gs_pipeline/config.py)
BG = np.array([14, 16, 20], dtype=np.uint8)
BASE_SECONDS = 36.0                # the stage durations below add up to this, --seconds scales them
SH_C0 = 0.28209479177387814        # colour = 0.5 + SH_C0 * f_dc (degree 0 spherical harmonic)

# Stages (full name for the 2x2 panel, short name for the step bar)
STEPS = [("Input point cloud", "Input"), ("Initialization", "Init"), ("Training", "Training"), ("Error", "Error"),
         ("Pruning", "Pruning"), ("New views", "New views"), ("New Gaussians", "New Gaussians"),
         ("Refinement loop", "Loop"), ("Final representation", "Final")]
INPUT, INIT, TRAIN, ERROR, PRUNE, VIEWS, POINTS, LOOP, FINAL = range(len(STEPS))
# Which PSNR of eval/iteration_<n>/metrics_views.json is shown (see gaussian_splatting_utils/eval_views.py)
PSNR_KEYS = {"render": "mean", "gt_mask": "mean_gt_mask", "full": "mean_full"}
# --psnr dataset: mean PSNR over the base training views instead (the q the pipeline optimizes, loop_summary.json;
# the final model is not measured by the pipeline: measure it with gs_pipeline.quality.measure first)
PSNR_CHOICES = sorted(PSNR_KEYS) + ["dataset"]

COL_INIT_CAMS = (110, 170, 255)
COL_CANDIDATE = (150, 150, 150)
COL_CHOSEN = (255, 214, 64)
COL_PICKED = (0.25, 1.0, 0.45)
COL_REMOVED = (1.0, 0.12, 0.08)
SCENE_COLOURS = [(255, 170, 90), (120, 200, 255), (150, 230, 140)]   # badges of the scenes in the 2x2 video
CLUSTER_COLORS = np.array([colormaps["tab10"](i)[:3] for i in range(10)], dtype=np.float32)


# ---------------------------------------------------------------- small helpers

def font(size, bold=False):
    for name in (["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]):
        try:
            return ImageFont.truetype(str(Path(os.environ.get("WINDIR", "C:/Windows"), "Fonts", name)), size)
        except OSError:
            pass
    return ImageFont.load_default()


def millions(n):
    return f"{n / 1e6:.2f} M" if n >= 1e6 else f"{n / 1e3:.0f} k"


def spaced(n):
    return f"{n:,}".replace(",", " ")


def ply_count(path):
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b"element vertex"):
                return int(line.split()[-1])
    raise ValueError(f"no vertex count in {path}")


def write_gaussian_ply(path, g):
    """Inverse of evaluation.read_gaussian_ply (3DGS PLYs have only float properties)."""
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(g)}"]
    header += [f"property float {n}" for n in g.dtype.names] + ["end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode())
        f.write(np.ascontiguousarray(g).tobytes())


def focal():
    return H / 2 / math.tan(math.radians(FOVY_DEG) / 2)


def project(X, R, t):
    """World points (n, 3) -> pixel coordinates (n, 2) and depth (n,) for the video camera."""
    Pc = np.asarray(X, dtype=np.float64) @ R.T + t
    z = Pc[:, 2]
    f = focal()
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = Pc[:, :2] / z[:, None] * f + [W / 2, H / 2]
    return uv, z


class VideoOut:
    """H.264 through Windows Media Foundation (the ffmpeg.exe of the pcb env does not start), mp4v as a fallback."""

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


# ---------------------------------------------------------------- point renderer

class PointRenderer:
    """Z-buffered splats of radius r pixels on the GPU; nearest point wins every pixel."""

    def __init__(self, device="cuda"):
        self.dev = device
        self.offsets = {}

    def disk(self, r):
        if r not in self.offsets:
            self.offsets[r] = [(du, dv) for du in range(-r, r + 1) for dv in range(-r, r + 1)
                               if du * du + dv * dv <= r * r + r]
        return self.offsets[r]

    def tensor(self, a):
        return torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32), device=self.dev)

    @torch.no_grad()
    def render(self, layers, R, t):
        """layers: [(xyz tensor (n, 3), rgb tensor (n, 3) in 0..1, radius)] -> uint8 image (H, W, 3)."""
        R_t, t_t = self.tensor(R), self.tensor(t)
        f = focal()
        proj = []
        for P, C, r in layers:
            if len(P) == 0:
                continue
            Pc = P @ R_t.T + t_t
            z = Pc[:, 2]
            ok = z > 1e-3
            u = Pc[:, 0] / z * f + W / 2
            v = Pc[:, 1] / z * f + H / 2
            ok &= (u > -r - 1) & (u < W + r) & (v > -r - 1) & (v < H + r)
            proj.append((u[ok].round().long(), v[ok].round().long(), z[ok], C[ok], r))

        def splats():
            for u, v, z, C, r in proj:
                for du, dv in self.disk(r):
                    uu, vv = u + du, v + dv
                    m = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
                    yield vv[m] * W + uu[m], z[m], C, m

        depth = torch.full((H * W,), float("inf"), device=self.dev)
        for pix, z, _, _ in splats():
            depth.scatter_reduce_(0, pix, z, reduce="amin")
        img = self.tensor(BG / 255.0).expand(H * W, 3).clone()
        for pix, z, C, m in splats():
            keep = z <= depth[pix]
            img[pix[keep]] = C[m][keep]
        return (img.view(H, W, 3).clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()


# ---------------------------------------------------------------- overlays

def frustum_lines(eye, target, size, aspect=2.0):
    """World line segments of a camera pyramid (apex at eye, image plane at distance size)."""
    R, _ = look_at(np.asarray(eye, dtype=np.float64), np.asarray(target, dtype=np.float64))
    hh = math.tan(math.radians(FOVY_DEG) / 2) * size
    hw = hh * aspect
    corners = [np.asarray(eye) + R.T @ np.array([sx * hw, sy * hh, size]) for sx, sy in
               [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
    return [(eye, c) for c in corners] + [(corners[i], corners[(i + 1) % 4]) for i in range(4)]


def draw_segments(img, segments, R, t, color, alpha, thickness=1):
    if alpha <= 0 or not segments:
        return img
    a = np.array([s[0] for s in segments], dtype=np.float64)
    b = np.array([s[1] for s in segments], dtype=np.float64)
    ua, za = project(a, R, t)
    ub, zb = project(b, R, t)
    layer = img.copy()
    lim = 4 * max(W, H)
    for i in range(len(segments)):
        if za[i] <= 1e-3 or zb[i] <= 1e-3:
            continue
        p, q = ua[i], ub[i]
        if np.abs(np.concatenate([p, q])).max() > lim:
            continue
        if np.linalg.norm(p - q) > 0.3 * W:   # a camera right next to the video camera would cover the frame
            continue
        cv2.line(layer, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), color, thickness,
                 cv2.LINE_AA)
    return cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)


def tile(img, size):
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def error_colors(e, vmax):
    lut = (np.array([colormaps["inferno"](i)[:3] for i in range(256)]) * 255).astype(np.uint8)
    return lut[np.clip(e / vmax * 255, 0, 255).astype(int)]


def shade(img, box, alpha=0.55):
    x0, y0, x1, y1 = box
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - alpha)).astype(np.uint8)


def right(d, x1, y, text, fnt, fill):
    b = d.textbbox((0, 0), text, font=fnt)
    d.text((x1 - (b[2] - b[0]), y), text, font=fnt, fill=fill)


# ---------------------------------------------------------------- scene video

class Scene:
    def __init__(self, a):
        self.a = a
        self.model = Path(a.model)
        self.viz = self.model / "viz"
        if not (self.viz / "round_0").exists():
            sys.exit(f"{self.viz}/round_0 not found - run pipeline.py with --save_viz first")
        self.work = Path(a.work or str(Path(a.out).with_suffix("")) + "_work")
        self.n_frames = int(round(a.seconds * FPS))
        self.scale = a.seconds / BASE_SECONDS

        print("reading point cloud", flush=True)
        self.xyz, self.rgb, _, _, _ = read_point_cloud(a.las)
        self.n_points = len(self.xyz)
        rng = np.random.default_rng(0)
        self.sub = np.sort(rng.choice(self.n_points, min(self.n_points, a.max_points), replace=False))
        self.cams0 = sorted(json.loads((self.viz / "cameras_initial.json").read_text()), key=lambda c: c["id"])
        self.rounds = sorted((p for p in self.viz.glob("round_*") if p.is_dir()), key=lambda p: int(p.name[6:]))
        summary = json.loads(Path(self.model, "loop_summary.json").read_text())
        self.history = summary.get("history", [])
        cfg = Path(self.model, "cfg_args").read_text()
        self.sh_degree = int(cfg.split("sh_degree=")[1].split(",")[0].strip(")"))
        self.source_path = cfg.split("source_path=")[1].split(",")[0].strip("')\"").replace("\\\\", "\\")
        # Which parts of the loop were on (pipeline.py --no_new_views / --no_new_points / --layer_masks).
        # Runs without run_args.json used the defaults.
        ra_path = self.viz / "run_args.json"
        ra = json.loads(ra_path.read_text()) if ra_path.exists() else {}
        self.new_views = not ra.get("no_new_views", False)
        self.new_points = not ra.get("no_new_points", False)
        self.sam = bool(ra.get("layer_masks"))
        self.off_steps = [k for k, on in ((VIEWS, self.new_views), (POINTS, self.new_points)) if not on]
        # Steps left out of the video (not of the run): not shown in the step bar at all
        self.hidden_steps = [LOOP] if getattr(a, "no_loop", False) else []
        self.variant = " \u00b7 ".join(["new views" if self.new_views else "no new views",
                                        "new points" if self.new_points else "no new points",
                                        "SAM masks" if self.sam else "no SAM"])
        self.setup_orbit()
        self.pr = PointRenderer()
        self.cache = {}

    # ------------------------------------------------ camera path
    def setup_orbit(self):
        lo, hi = np.percentile(self.xyz, [1, 99], axis=0)
        self.center = (lo + hi) / 2
        self.radius = float(np.linalg.norm(hi - lo) / 2)
        pos = np.array([c["position"] for c in self.cams0])
        d = np.linalg.norm(pos - self.center, axis=1)
        dist = float(np.percentile(d, 90)) * self.a.dist_scale
        far = pos[d >= 0.8 * np.percentile(d, 90)]
        elev = np.degrees(np.arcsin(np.clip((far[:, 1] - self.center[1]) /
                                            np.linalg.norm(far - self.center, axis=1), -1, 1)))
        elev = float(np.clip(np.median(elev), 20, 55)) if self.a.elevation is None else self.a.elevation
        self.target = self.center.copy()
        th0 = math.radians(self.a.start_deg)
        e = math.radians(elev)
        self.eyes = [self.center + dist * np.array([math.cos(e) * math.cos(th), math.sin(e), math.cos(e) * math.sin(th)])
                     for th in (th0 + 2 * math.pi * i / self.n_frames for i in range(self.n_frames))]
        self.cam_size = 0.035 * self.radius
        print(f"orbit: center {np.round(self.center, 2)}, distance {dist:.2f}, elevation {elev:.1f} deg", flush=True)

    def view(self, i):
        return look_at(self.eyes[i], self.target)

    # ------------------------------------------------ numbers shown in the video
    def psnr(self, checkpoint):
        if self.a.psnr == "dataset":
            h = next((h for h in self.history if str(h["checkpoint"]) == str(checkpoint)), None)
            if h is not None:
                return h["q"]
            p = Path(self.model, "train", f"ours_{checkpoint}", "scores.json")
            if not p.exists():
                print(f"no dataset PSNR for iteration {checkpoint} ({p} missing)", flush=True)
                return None
            scores = json.loads(p.read_text())
            mse = np.array([scores[f"{i:05d}"]["psnr"] for i in range(len(self.cams0))])
            return float(np.mean(-10 * np.log10(mse + 1e-10)))   # as gs_pipeline.quality.calculate_quality
        p = Path(self.model, "eval", f"iteration_{checkpoint}", "metrics_views.json")
        if not p.exists():
            return None
        return json.loads(p.read_text()).get(PSNR_KEYS[self.a.psnr], {}).get("PSNR")

    def round_label(self, k):
        h = next((h for h in self.history if h["loop"] == k), None)
        if h is None:
            return f"round {k}"
        lab = f"round {k} \u00b7 {millions(h['N'])} Gaussians"
        p = self.psnr(h["checkpoint"])
        return lab + (f" \u00b7 PSNR {p:.2f} dB" if p is not None else "")

    def final_label(self):
        n = ply_count(self.viz / "final.ply")
        r = point_count(self.a.las) * 8 / (n * gaussian_bytes(self.sh_degree))
        final_it = next(Path(self.model, "point_cloud").glob("iteration_*"), None)
        p = self.psnr(final_it.name.split("_")[1]) if final_it else None
        return f"{millions(n)} Gaussians \u00b7 {r:.1f}\u00d7 compression" + (f" \u00b7 PSNR {p:.2f} dB" if p else "")

    # ------------------------------------------------ timeline
    def build_shots(self):
        s = self.scale
        r0 = self.viz / "round_0"
        shots = []

        def add(stage, dur, kind, fade=0.35, **kw):
            start = shots[-1]["end"] if shots else 0.0
            shots.append(dict(stage=stage, start=start, end=start + dur * s, kind=kind, fade=fade * s, **kw))

        add(INPUT, 3.5, "input", fade=0)
        add(INIT, 2.5, "gs", ply=self.viz / "train" / "iteration_1.ply", label=("iteration 1", True))
        for it in (500, 1500, 4000, 9000):
            add(TRAIN, 0.75, "gs", fade=0.2, ply=self.viz / "train" / f"iteration_{it}.ply",
                label=(f"iteration {spaced(it)}", True))
        ck0 = self.history[0]["checkpoint"] if self.history else 17000
        add(TRAIN, 1.5, "gs", fade=0.2, ply=r0 / "trained.ply", label=(f"iteration {spaced(ck0)}", True))

        # error -> pruning -> new views -> new Gaussians: 14 s; stages that were off in this run are left out and
        # their time goes to the others, so every variant has the same length
        n_removed = ply_count(r0 / "trained.ply") - ply_count(r0 / "pruned.ply")
        if self.new_views and self.new_points:
            t_err, t_prune, t_clu, t_views, t_pick = 3.5, 3.0, 2.0, 3.0, 2.5
        elif self.new_views:
            t_err, t_prune, t_clu, t_views, t_pick = 4.0, 3.5, 2.5, 4.0, 0
        elif self.new_points:
            t_err, t_prune, t_clu, t_views, t_pick = 4.5, 4.0, 0, 0, 5.5
        else:
            t_err, t_prune, t_clu, t_views, t_pick = 7.0, 7.0, 0, 0, 0
        add(ERROR, t_err, "error", label=("", False))
        removed = ("\u2212" + spaced(n_removed) + " Gaussians", True)
        add(PRUNE, 0.25 * t_prune, "gs", ply=r0 / "trained.ply", label=("", False))
        add(PRUNE, 0.45 * t_prune, "gs", fade=0.3, ply=self.work / "pruned_red.ply", label=removed)
        add(PRUNE, 0.30 * t_prune, "gs", fade=0.3, ply=r0 / "pruned.ply", label=removed)
        if t_clu:
            add(VIEWS, t_clu, "clusters")
            add(VIEWS, t_views, "views", fade=0.25)
        if t_pick:
            add(POINTS, t_pick, "picked", reveal=True)

        later = self.rounds[1:]
        if self.a.no_loop:   # no round montage: its time goes to the final orbit
            later = []
        elif len(later) > 6:   # keep the montage readable
            later = [later[i] for i in np.linspace(0, len(later) - 1, 6).round().astype(int)]
        elif not later:
            later = [r0]
        per = 5.5 / max(1, len(later))
        for rd in later:
            k = int(rd.name[6:])
            ply = rd / "trained.ply" if rd != r0 else (rd / "added.ply" if (rd / "added.ply").exists()
                                                         else rd / "trained.ply")
            add(LOOP, per, "gs", fade=min(0.3, per / 3), ply=ply, label=(self.round_label(k), False))
        add(FINAL, BASE_SECONDS - shots[-1]["end"] / s, "gs", ply=self.viz / "final.ply",
            label=(self.final_label(), False))
        shots[-1]["end"] = self.n_frames / FPS   # rounding: the last shot ends exactly with the video
        for sh in shots:
            sh["f0"] = max(0, int(math.floor((sh["start"] - sh["fade"]) * FPS)))
            sh["f1"] = min(self.n_frames, int(math.ceil(sh["end"] * FPS)))
        self.shots = shots

    def write_pruned_red(self):
        """The trained model of round 0 with every Gaussian that pruning removes coloured red, with its own opacity
        and size (raising the opacity of the large transparent ones would cover the whole scene and exaggerate what
        pruning removes). Pruning keeps an unchanged subset of the rows (prune_gaussians.py)."""
        out = self.work / "pruned_red.ply"
        if out.exists():
            return
        r0 = self.viz / "round_0"
        tr, pr = read_gaussian_ply(r0 / "trained.ply"), read_gaussian_ply(r0 / "pruned.ply")
        kept = set(map(tuple, np.stack([pr["x"], pr["y"], pr["z"]], 1).tolist()))
        removed = np.array([p not in kept for p in map(tuple, np.stack([tr["x"], tr["y"], tr["z"]], 1).tolist())])
        g = tr.copy()
        for c, v in zip(("f_dc_0", "f_dc_1", "f_dc_2"), COL_REMOVED):
            g[c][removed] = (v - 0.5) / SH_C0
        for name in g.dtype.names:
            if name.startswith("f_rest_"):
                g[name][removed] = 0
        self.work.mkdir(parents=True, exist_ok=True)
        write_gaussian_ply(out, g)
        print(f"pruning: {removed.sum()} of {len(tr)} Gaussians removed", flush=True)

    # ------------------------------------------------ error view
    def choose_error_view(self):
        """An overview training view with high error: far from the scene, looking down at 20-65 degrees, and at the
        90th percentile of the error among those views (the very worst ones are mostly odd views)."""
        if self.a.error_view is not None:
            return self.cams0[self.a.error_view]
        scores = json.loads(Path(self.model, "scores_loop0.json").read_text())
        pos = np.array([c["position"] for c in self.cams0])
        d = np.linalg.norm(pos - self.center, axis=1)
        elev = np.degrees(np.arcsin(np.clip((pos[:, 1] - self.center[1]) / d, -1, 1)))
        mse = np.array([scores.get(f"{i:05d}", {}).get("psnr") or np.nan for i in range(len(self.cams0))])
        ok = (d >= np.median(d)) & (elev >= 20) & (elev <= 65) & np.isfinite(mse)
        if not ok.any():
            ok = np.isfinite(mse)
        cand = np.where(ok)[0]
        target = np.percentile(mse[cand], 90)
        i = cand[np.argmin(np.abs(mse[cand] - target))]
        print(f"error view: camera {i} ({self.cams0[i]['img_name']}), MSE {mse[i]:.4g}", flush=True)
        return self.cams0[i]

    # ------------------------------------------------ Gaussian frames (gaussian_splatting env)
    def render_gaussians(self):
        self.write_pruned_red()
        segments = []
        for i, sh in enumerate(self.shots):
            if sh["kind"] != "gs":
                continue
            sh["raw"] = self.work / "raw" / f"{Path(sh['ply']).parent.name}_{Path(sh['ply']).stem}"
            frames = [{"index": f, "eye": self.eyes[f].tolist(), "target": self.target.tolist()}
                      for f in range(sh["f0"], sh["f1"])]
            segments.append({"ply": str(sh["ply"]), "out_dir": str(sh["raw"]), "frames": frames})
        self.err_cam = self.choose_error_view()
        self.err_render = self.work / "raw" / f"error_view_{self.err_cam['id']}.png"
        # black background like measure_views.py (white_background=False), so the error matches the pipeline's
        views = [{"ply": str(self.viz / "round_0" / "trained.ply"), "out": str(self.err_render),
                  "camera": self.err_cam, "background": [0, 0, 0]}]
        jobs = {"width": W, "height": H, "fovy_deg": FOVY_DEG, "sh_degree": self.sh_degree,
                "background": (BG / 255.0).tolist(),
                "zfar": float(20 * (self.radius + np.linalg.norm(self.eyes[0] - self.center))),
                "segments": segments, "views": views}
        self.work.mkdir(parents=True, exist_ok=True)
        path = self.work / "gs_jobs.json"
        path.write_text(json.dumps(jobs))
        print(f"rendering Gaussians ({sum(len(s['frames']) for s in segments)} frames)", flush=True)
        run_in_gs_env(GS_UTILS / "render_orbit.py", "--jobs", path)

    # ------------------------------------------------ point cloud stages
    def layers(self, kind):
        """GPU tensors for a point stage. The last two stages are kept, so a cross-fade between two point stages
        does not upload the points again on every frame."""
        if kind in self.cache:
            return self.cache[kind]
        while len(self.cache) >= 2:
            self.cache.pop(next(iter(self.cache)))
        torch.cuda.empty_cache()
        r0 = self.viz / "round_0"
        T = self.pr.tensor
        sub = self.sub
        pr = self.a.point_radius
        if kind == "input":
            L = [(T(self.xyz[sub]), T(self.rgb[sub]), pr)]
        elif kind == "error":
            E = np.load(r0 / "E.npy")
            C = np.load(r0 / "C.npy")
            idx = sub[np.isfinite(E[sub])]
            seen = C[idx] > 0
            vmax = np.percentile(E[idx][seen], 99) if seen.any() else 1.0
            col = np.full((len(idx), 3), 0.22, dtype=np.float32)
            col[seen] = error_colors(E[idx][seen], vmax) / 255.0
            L = [(T(self.xyz[idx]), T(col), pr + 1)]   # the stride leaves half the points out: bigger splats
        elif kind in ("clusters", "views", "picked"):
            dim = 0.18 if kind != "picked" else 0.3
            L = [(T(self.xyz[sub]), T(self.rgb[sub] * dim), pr)]
            if kind == "picked":
                picked = np.load(r0 / "picked.npy")
                L.append((T(self.xyz[picked]), T(np.tile(COL_PICKED, (len(picked), 1))), pr + 2))
            else:
                hi = np.load(r0 / "hi_idx.npy")
                lab = np.load(r0 / "hi_labels.npy")
                # DBSCAN noise (high error, but in no cluster) stays in the background, clusters stand out
                noise = lab < 0
                L.append((T(self.xyz[hi[noise]]), T(np.full((noise.sum(), 3), 0.32, np.float32)), pr))
                L.append((T(self.xyz[hi[~noise]]), T(CLUSTER_COLORS[lab[~noise] % 10]), pr + 2))
        else:
            raise ValueError(kind)
        self.cache[kind] = L
        return L

    def point_frame(self, sh, f):
        R, t = self.view(f)
        kind = sh["kind"]
        rel = f / FPS - sh["start"]
        dur = sh["end"] - sh["start"]
        layers = self.layers(kind)
        if sh.get("reveal"):   # new Gaussians appear one after another over the first 35 % of the shot
            P, C, r = layers[1]
            n = int(len(P) * np.clip(rel / (0.35 * dur), 0, 1))
            layers = [layers[0], (P[:n], C[:n], r)]
            sh["live_label"] = ("+" + spaced(n) + " Gaussians", True)
        img = self.pr.render(layers, R, t)
        views = json.loads((self.viz / "round_0" / "views.json").read_text()) if kind in ("views", "picked") else None
        size = self.cam_size
        if kind == "input":
            a = float(np.clip((rel - 0.3 * dur) / (0.25 * dur), 0, 1)) * 0.75
            segs = []
            for c in self.cams0:
                eye = np.array(c["position"])
                segs += frustum_lines(eye, eye + np.array(c["rotation"])[:, 2], size)
            img = draw_segments(img, segs, R, t, COL_INIT_CAMS, a)
        elif kind == "clusters":
            lab = np.load(self.viz / "round_0" / "hi_labels.npy")
            sh["live_label"] = (f"{len(set(lab.tolist()) - {-1})} high-error clusters", False)
        elif kind == "views":
            segs = [s for v in views["candidates"] for s in frustum_lines(v["eye"], v["target"], size * 1.6)]
            img = draw_segments(img, segs, R, t, COL_CANDIDATE, float(np.clip(rel / (0.15 * dur), 0, 1)) * 0.8)
            n = len(views["chosen"])
            shown = int(np.clip((rel - 0.2 * dur) / (0.65 * dur) * n + 1, 0, n)) if n else 0
            for v in views["chosen"][:shown]:
                img = draw_segments(img, [(v["eye"], v["target"])], R, t, COL_CHOSEN, 0.45)
                img = draw_segments(img, frustum_lines(v["eye"], v["target"], size * 1.6), R, t, COL_CHOSEN, 1.0, 2)
            sh["live_label"] = (f"{len(views['candidates'])} candidates \u2192 {shown} selected", False)
        elif kind == "picked" and self.new_views:   # optimize() picks views also when they are not captured
            segs = [s for v in views["chosen"] for s in frustum_lines(v["eye"], v["target"], size * 1.6)]
            img = draw_segments(img, segs, R, t, COL_CHOSEN, 0.5, 2)
        elif kind == "error":
            img = self.error_inset(img)
        return img

    def error_inset(self, img):
        """Ground truth, render and per-pixel error of the chosen training view, as a column on the right."""
        if not hasattr(self, "_inset"):
            gt_path = Path(self.source_path, "images", self.err_cam["img_name"])
            gt = np.asarray(Image.open(gt_path).convert("RGB"), dtype=np.float32) / 255
            rend = np.asarray(Image.open(self.err_render).convert("RGB"), dtype=np.float32) / 255
            if rend.shape != gt.shape:
                rend = cv2.resize(rend, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
            err = ((rend - gt) ** 2).mean(2)   # per-pixel squared error as in measure_views.py
            # sqrt scale: the error is concentrated in few pixels, a linear scale shows almost only black
            se = np.sqrt(err)
            tiles = [("ground truth", (gt * 255).astype(np.uint8)), ("render", (rend * 255).astype(np.uint8)),
                     ("error", error_colors(se, max(np.percentile(se, 99.5), 1e-8)))]
            tw, th, pad, top = 288, 144, 8, 24
            panel = np.zeros((len(tiles) * (th + top) + pad, tw + 2 * pad, 3), np.uint8)
            panel[:] = (8, 9, 12)
            pim = Image.fromarray(panel)
            d = ImageDraw.Draw(pim)
            for k, (name, im) in enumerate(tiles):
                y = k * (th + top) + top
                d.text((pad, y - 21), name, font=font(15), fill=(220, 220, 220))
                pim.paste(Image.fromarray(tile(im, (tw, th))), (pad, y))
            self._inset = np.asarray(pim)
        ph, pw = self._inset.shape[:2]
        x0, y0 = W - pw - 18, 84
        out = img.copy()
        out[y0:y0 + ph, x0:x0 + pw] = (0.12 * out[y0:y0 + ph, x0:x0 + pw] + 0.88 * self._inset).astype(np.uint8)
        return out

    # ------------------------------------------------ frames
    def shot_frame(self, sh, f):
        if sh["kind"] == "gs":
            return np.asarray(Image.open(sh["raw"] / f"{f:05d}.png").convert("RGB"))
        return self.point_frame(sh, f)

    def label(self, sh):
        if sh.get("live_label"):
            return sh["live_label"]
        if sh.get("label"):
            return sh["label"]
        if sh["kind"] == "input":
            return (f"{millions(self.n_points)} points \u00b7 {len(self.cams0)} views"
                    + (" \u00b7 SAM masks" if self.sam else ""), False)
        return ("", False)

    def run(self):
        self.build_shots()
        self.render_gaussians()
        base_dir = self.work / "base"
        base_dir.mkdir(parents=True, exist_ok=True)
        out = VideoOut(self.a.out, (W, H))
        labels = []
        print(f"compositing {self.n_frames} frames", flush=True)
        for f in range(self.n_frames):
            tsec = f / FPS
            i = next(k for k, sh in enumerate(self.shots) if tsec < sh["end"] or k == len(self.shots) - 1)
            sh = self.shots[i]
            img = self.shot_frame(sh, f)
            cur = sh
            if i + 1 < len(self.shots):
                nx = self.shots[i + 1]
                if nx["fade"] > 0 and tsec >= sh["end"] - nx["fade"]:
                    a = (tsec - (sh["end"] - nx["fade"])) / nx["fade"]
                    img = cv2.addWeighted(self.shot_frame(nx, f), a, img, 1 - a, 0)
                    if a >= 0.5:
                        cur = nx
            text, big = self.label(cur)
            lab = {"stage": cur["stage"], "text": text, "big": big}
            labels.append(lab)
            Image.fromarray(img).save(base_dir / f"{f:05d}.jpg", quality=93)
            out.write(overlay_single(img, lab, self.a.name, f / max(1, self.n_frames - 1), self.off_steps,
                                     self.variant, self.hidden_steps))
            if (f + 1) % 120 == 0:
                print(f"  {f + 1}/{self.n_frames}", flush=True)
        out.close()
        (self.work / "labels.json").write_text(json.dumps(
            {"name": self.a.name, "variant": self.variant, "off_steps": self.off_steps,
             "hidden_steps": self.hidden_steps, "labels": labels}))
        print(f"wrote {self.a.out}", flush=True)


# ---------------------------------------------------------------- text overlays

def overlay_single(img, lab, name, progress, off_steps=(), variant="", hidden_steps=()):
    """Scene type and variant top right, one short number top left (big for iterations and counts),
    the stage only in the step bar at the bottom."""
    img = img.copy()
    shade(img, (0, 0, W, 72), 0.5)
    shade(img, (0, H - 46, W, H), 0.6)
    pim = Image.fromarray(img)
    d = ImageDraw.Draw(pim)
    if lab["text"]:
        if lab["big"]:
            d.text((24, 6), lab["text"], font=font(44, True), fill=(255, 255, 255))
        else:
            d.text((24, 20), lab["text"], font=font(24), fill=(230, 232, 238))
    right(d, W - 24, 10, name, font(26, True), (255, 255, 255))
    right(d, W - 24, 44, variant, font(15), (175, 180, 190))
    step_bar(d, lab["stage"], 16, H - 36, W - 32, font(17), font(18, True), off_steps, hidden_steps)
    d.line([(0, H - 2), (int(W * progress), H - 2)], fill=(255, 214, 64), width=3)
    return np.asarray(pim)


def step_colour(k, active):
    return (255, 214, 64) if k == active else ((200, 200, 200) if k < active else (110, 115, 125))


def step_bar(d, active, x, y, width, f, fb, off_steps=(), hidden_steps=()):
    shown = [(k, s) for k, (_, s) in enumerate(STEPS) if k not in hidden_steps]
    n = len(shown)
    for j, (k, s) in enumerate(shown):
        cx = x + width * (j + 0.5) / n
        fnt = fb if k == active else f
        b = d.textbbox((0, 0), s, font=fnt)
        tx = cx - (b[2] - b[0]) / 2
        if k in off_steps:   # this part of the loop was switched off in the run: struck through
            d.text((tx, y), s, font=fnt, fill=(80, 84, 92))
            d.line([(tx - 2, y + 12), (tx + b[2] - b[0] + 2, y + 12)], fill=(150, 70, 70), width=2)
            continue
        d.text((tx, y), s, font=fnt, fill=step_colour(k, active))


# ---------------------------------------------------------------- error overview video

def error_video(a):
    """One orbit around the point cloud coloured by the per-point (reprojected) error of one round."""
    sc = Scene(a)
    rd = sc.viz / f"round_{a.round}"
    E = np.load(rd / "E.npy")
    C = np.load(rd / "C.npy")
    idx = sc.sub[np.isfinite(E[sc.sub])]       # points optimize() evaluated (every <stride>-th point)
    seen = C[idx] > 0
    vmax = float(np.percentile(E[idx][seen], 99))
    col = np.full((len(idx), 3), 0.22, dtype=np.float32)
    col[seen] = error_colors(E[idx][seen], vmax) / 255.0
    layers = [(sc.pr.tensor(sc.xyz[idx]), sc.pr.tensor(col), a.point_radius)]
    h = next((h for h in sc.history if h["loop"] == a.round), {})
    model = f"model of round {a.round}" + (f" (iteration {spaced(h['checkpoint'])})" if h else "")
    stats = (f"{spaced(len(idx))} points evaluated \u00b7 {spaced(int(seen.sum()))} seen by the training views \u00b7 "
             f"mean error {E[idx][seen].mean():.2e}")

    bw, bh = 360, 14
    bar = error_colors(np.tile(np.linspace(0, vmax, bw), (bh, 1)), vmax)
    out = VideoOut(a.out, (W, H))
    for f in range(sc.n_frames):
        R, t = sc.view(f)
        img = sc.pr.render(layers, R, t)
        shade(img, (0, 0, W, 86), 0.5)
        shade(img, (0, H - 70, W, H), 0.6)
        x0, y0 = W - bw - 40, H - 44
        img[y0:y0 + bh, x0:x0 + bw] = bar
        pim = Image.fromarray(img)
        d = ImageDraw.Draw(pim)
        d.text((24, 10), "Reprojected error", font=font(30, True), fill=(255, 255, 255))
        d.text((24, 52), f"per-pixel squared error of the training views projected onto the points \u2014 {model}",
               font=font(18), fill=(205, 210, 220))
        right(d, W - 24, 12, a.name, font(22, True), (255, 255, 255))
        right(d, W - 24, 44, sc.variant, font(15), (175, 180, 190))
        d.text((24, H - 58), stats, font=font(16), fill=(205, 210, 220))
        d.text((24, H - 34), "grey: not seen by any training view", font=font(15), fill=(150, 150, 155))
        d.text((x0, y0 - 22), "error (MSE)   0", font=font(15), fill=(220, 220, 220))
        right(d, x0 + bw, y0 - 22, f"\u2265 {vmax:.2e} (99th pct.)", font(15), (220, 220, 220))
        d.line([(0, H - 2), (int(W * f / max(1, sc.n_frames - 1)), H - 2)], fill=(255, 214, 64), width=3)
        out.write(np.asarray(pim))
        if (f + 1) % 120 == 0:
            print(f"  {f + 1}/{sc.n_frames}", flush=True)
    out.close()
    print(f"wrote {a.out}", flush=True)


# ---------------------------------------------------------------- still images

def stills(a):
    """PNG stills of round 0 from a few sides of the orbit, without text:
    <az> = 000, 090, ... on the video orbit, top = one steep view (--top_elevation)
    error_<az>.png          per-point (reprojected) error, inferno, grey = not seen by any training view
    new_gaussians_<az>.png  the picked points where Gaussians were added (green) on the dimmed point cloud
    new_cameras_<az>.png    high-error clusters + candidate (grey) and selected (yellow) camera frustums;
                            named new_cameras_not_captured_* for runs with --no_new_views (selected, never used)
    error_colorbar.png      the error colour scale"""
    out = Path(a.out_dir)
    a.out = a.out or str(out / "stills.mp4")   # Scene needs it only for the default work folder
    a.work = a.work or str(out / "work")
    sc = Scene(a)
    out.mkdir(parents=True, exist_ok=True)
    r0 = sc.viz / "round_0"
    # (azimuth, elevation) of every image: the video orbit (same distance and elevation) plus one steep view,
    # where the cameras in a street or around an object do not overlap so much
    dist = float(np.linalg.norm(sc.eyes[0] - sc.center))
    elev0 = math.degrees(math.asin((sc.eyes[0][1] - sc.center[1]) / dist))
    poses = [(float(x), elev0) for x in a.angles.split(",")] + [(float(a.angles.split(",")[0]), a.top_elevation)]
    eyes = [sc.center + dist * np.array([math.cos(math.radians(e)) * math.cos(math.radians(az)), math.sin(math.radians(e)),
                                         math.cos(math.radians(e)) * math.sin(math.radians(az))]) for az, e in poses]
    tags = [f"{int(az):03d}" for az, _ in poses[:-1]] + ["top"]
    angles = poses
    views = json.loads((r0 / "views.json").read_text())
    size = sc.cam_size * 1.6

    E = np.load(r0 / "E.npy")
    seen_all = np.load(r0 / "C.npy") > 0
    idx = sc.sub[np.isfinite(E[sc.sub])]
    vmax = float(np.percentile(E[idx][seen_all[idx]], 99))

    jobs = {"error": sc.layers("error")}
    if sc.new_points:
        jobs["new_gaussians"] = sc.layers("picked")
    jobs["new_cameras" if sc.new_views else "new_cameras_not_captured"] = sc.layers("views")
    for name, layers in jobs.items():
        for tag, eye in zip(tags, eyes):
            R, t = look_at(eye, sc.target)
            img = sc.pr.render(layers, R, t)
            if name.startswith("new_cameras"):
                segs = [s for v in views["candidates"] for s in frustum_lines(v["eye"], v["target"], size)]
                img = draw_segments(img, segs, R, t, COL_CANDIDATE, 0.8)
                for v in views["chosen"]:
                    img = draw_segments(img, [(v["eye"], v["target"])], R, t, COL_CHOSEN, 0.45)
                    img = draw_segments(img, frustum_lines(v["eye"], v["target"], size), R, t, COL_CHOSEN, 1.0, 2)
            Image.fromarray(img).save(out / f"{name}_{tag}.png")
        print(f"{name}: {len(angles)} images", flush=True)

    bar = error_colors(np.tile(np.linspace(0, vmax, 512), (24, 1)), vmax)
    pim = Image.new("RGB", (600, 70), tuple(int(c) for c in BG))
    pim.paste(Image.fromarray(bar), (44, 8))
    d = ImageDraw.Draw(pim)
    d.text((44, 38), "0", font=font(16), fill=(220, 220, 220))
    right(d, 556, 38, f"≥ {vmax:.2e} (99th percentile, MSE)", font(16), (220, 220, 220))
    pim.save(out / "error_colorbar.png")
    (out / "stills.json").write_text(json.dumps({
        "model": str(sc.model), "azimuth_elevation_deg": dict(zip(tags, angles)), "error_vmax": vmax,
        "n_clusters": len(set(np.load(r0 / "hi_labels.npy").tolist()) - {-1}),
        "n_candidates": len(views["candidates"]), "n_selected": len(views["chosen"]),
        "new_views_captured": sc.new_views, "n_new_gaussians": int(len(np.load(r0 / "picked.npy"))),
        "new_points_added": sc.new_points}, indent=2))
    print(f"wrote {out}", flush=True)


# ---------------------------------------------------------------- 2x2 video

def combine(a):
    works = [Path(w) for w in a.work]
    if len(works) != 3:
        sys.exit("combine expects exactly three --work folders (the fourth cell shows the stages)")
    data = [json.loads((w / "labels.json").read_text()) for w in works]
    names = a.names or [d["name"] for d in data]
    n = min(len(d["labels"]) for d in data)
    CW, CH = 960, 540
    out = VideoOut(a.out, (2 * CW, 2 * CH))
    for f in range(n):
        canvas = np.zeros((2 * CH, 2 * CW, 3), np.uint8)
        for k, w in enumerate(works):
            img = tile(np.asarray(Image.open(w / "base" / f"{f:05d}.jpg").convert("RGB")), (CW, CH)).copy()
            lab = data[k]["labels"][f]
            shade(img, (0, 0, CW, 78), 0.5)
            pim = Image.fromarray(img)
            d = ImageDraw.Draw(pim)
            d.text((16, 6), names[k], font=font(22, True), fill=SCENE_COLOURS[k])
            right(d, CW - 16, 12, data[k].get("variant", ""), font(14), (175, 180, 190))
            if lab["text"]:
                if lab["big"]:
                    d.text((16, 34), lab["text"], font=font(30, True), fill=(255, 255, 255))
                else:
                    d.text((16, 40), lab["text"], font=font(17), fill=(230, 232, 238))
            r, c = divmod(k, 2)
            canvas[r * CH:(r + 1) * CH, c * CW:(c + 1) * CW] = np.asarray(pim)
        # The scenes may skip stages (ablation variants), so each one can be in a different stage:
        # the panel lists all stages and marks where every scene is
        stages = [d_["labels"][f]["stage"] for d_ in data]
        pim = Image.fromarray(canvas)
        d = ImageDraw.Draw(pim)
        x0, y0 = CW + 48, CH + 30
        # A step is listed unless every scene video left it out (--no_loop)
        shown = [k for k in range(len(STEPS)) if not all(k in d_.get("hidden_steps", []) for d_ in data)]
        y0 += (len(STEPS) - len(shown)) * 26   # keep the list centred
        for j, k in enumerate(shown):
            full = STEPS[k][0]
            y = y0 + j * 52
            here = [i for i, s in enumerate(stages) if s == k]
            col = (255, 214, 64) if here else ((200, 200, 200) if k < max(stages) else (110, 115, 125))
            d.text((x0, y), f"{j + 1}  {full}", font=font(26, bool(here)), fill=col)
            bx = x0 + 340
            for i in here:   # one badge per scene that is in this stage now
                b = d.textbbox((0, 0), names[i], font=font(16, True))
                bw = b[2] - b[0] + 16
                d.rounded_rectangle([bx, y + 4, bx + bw, y + 30], radius=6, fill=SCENE_COLOURS[i])
                d.text((bx + 8, y + 6), names[i], font=font(16, True), fill=(15, 15, 18))
                bx += bw + 8
            off = [names[i] for i in range(len(data)) if k in data[i].get("off_steps", [])]
            if off and not here:
                d.text((bx, y + 8), "off: " + ", ".join(off), font=font(14), fill=(150, 90, 90))
        d.line([(0, 2 * CH - 2), (int(2 * CW * f / max(1, n - 1)), 2 * CH - 2)], fill=(255, 214, 64), width=4)
        d.line([(CW, 0), (CW, 2 * CH)], fill=(40, 44, 52), width=2)
        d.line([(0, CH), (2 * CW, CH)], fill=(40, 44, 52), width=2)
        out.write(np.asarray(pim))
        if (f + 1) % 120 == 0:
            print(f"  {f + 1}/{n}", flush=True)
    out.close()
    print(f"wrote {a.out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("scene", help="video of one run made with pipeline.py --save_viz")
    e = sp.add_parser("error", help="one orbit around the points coloured by the reprojected error of one round")
    st = sp.add_parser("stills", help="PNG stills of the error, the new Gaussians and the new cameras (round 0)")
    for q, seconds, radius, max_points in ((s, 36.0, 1, 8_000_000), (e, 24.0, 2, 40_000_000),
                                           (st, 36.0, 1, 40_000_000)):
        q.add_argument("--model", required=True, help="model folder of the run (<work_root>/output/<name>...)")
        q.add_argument("--las", required=True, help="the LAS file of the run")
        q.add_argument("--name", required=q is not st, default="", help="scene label shown in the video, e.g. Aerial")
        q.add_argument("--out", required=q is not st, help="output .mp4")
        q.add_argument("--work", help="folder for intermediate frames (default <out>_work)")
        q.add_argument("--seconds", type=float, default=seconds, help="video length; one orbit takes the whole video")
        q.add_argument("--dist_scale", type=float, default=1.0, help="orbit distance relative to the capture cameras")
        q.add_argument("--elevation", type=float, help="orbit elevation in degrees (default: from the capture cameras)")
        q.add_argument("--start_deg", type=float, default=0.0, help="azimuth where the orbit starts")
        q.add_argument("--point_radius", type=int, default=radius, help="splat radius of points in pixels")
        q.add_argument("--max_points", type=int, default=max_points, help="points drawn (random subset above this)")
    s.add_argument("--psnr", choices=PSNR_CHOICES, default="gt_mask",
                   help="PSNR shown: test views render-masked, gt_mask or full image (eval_views.py), "
                        "or dataset = mean over the base training views")
    s.add_argument("--no_loop", action="store_true",
                   help="leave out the refinement-loop montage (rounds); its time goes to the final orbit")
    s.add_argument("--error_view", type=int, help="training camera id for the error inset (default: chosen)")
    e.add_argument("--round", type=int, default=0, help="loop round whose error is shown (viz/round_<k>)")
    st.add_argument("--out_dir", required=True, help="folder for the PNGs")
    st.add_argument("--angles", default="0,90,180,270", help="orbit azimuths (deg) of the images")
    st.add_argument("--size", default="1920x1080", help="image size WxH")
    st.add_argument("--top_elevation", type=float, default=70.0, help="elevation (deg) of the extra steep image")
    c = sp.add_parser("combine", help="2x2 video of three scene videos (their --work folders)")
    c.add_argument("--work", nargs="+", required=True)
    c.add_argument("--names", nargs="+")
    c.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "scene":
        Scene(a).run()
    elif a.cmd == "error":
        error_video(a)
    elif a.cmd == "stills":
        # The renderer and the overlays read the image size from the module globals
        global W, H
        W, H = (int(x) for x in a.size.lower().split("x"))
        stills(a)
    else:
        combine(a)


if __name__ == "__main__":
    main()
