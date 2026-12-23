"""Interactive viewer for a LOD model (lod_pipeline.py / tile_lod_pipeline.py output).
Runs in the gaussian_splatting env, needs a display. The window is Tkinter (reliable mouse wheel on Windows).

conda run -n gaussian_splatting --no-capture-output python gaussian_splatting_utils/lod_viewer.py -m output/<name>_lod_sh3

Opens full screen and renders at the window's resolution (--windowed: a --width x --height window that can be
resized; --scale < 1 renders at a lower resolution and upscales, for speed).
Mouse: left drag orbit, right (or middle) drag pan, wheel zoom in / out (Shift + wheel: fine steps).
Keys:  v      toggle full screen / window
       w / s  closer / farther       a / d  orbit left / right      r / f  orbit up / down
       m      mode: blend -> finest -> cut 0 -> cut 1 ... (what is drawn)
       c      colour every Gaussian by its level (blended ones mix the colours)
       [ / ]  LOD bias: act as if the camera were farther / closer (blend mode)
       1..9   jump to the camera distance level (key - 1) was trained at
       p      save a screenshot to <model>/viewer_<n>.png
       x/Esc  quit
The overlay shows the camera distance, how many Gaussians are drawn (per level) and how many are in transition.
"""
import argparse
import json
import math
import sys
import time
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaussian-splatting"))
from gaussian_renderer import render
import lod_tree as lt
from render_views import make_perspective_camera

PALETTE = np.array([[0.90, 0.25, 0.20], [0.95, 0.65, 0.15], [0.30, 0.75, 0.30], [0.20, 0.55, 0.95],
                    [0.65, 0.35, 0.85], [0.95, 0.40, 0.70], [0.40, 0.85, 0.85], [0.6, 0.6, 0.6]], dtype=np.float32)


class Orbit:
    def __init__(self, target, distance):
        self.target = np.asarray(target, dtype=np.float64)
        self.distance = float(distance)
        self.yaw, self.pitch = 0.6, 0.6

    def eye(self):
        cp = math.cos(self.pitch)
        d = np.array([cp * math.sin(self.yaw), math.sin(self.pitch), cp * math.cos(self.yaw)])
        return self.target + self.distance * d

    def pan(self, dx, dy, fovy, height):
        fwd = self.target - self.eye()
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 1, 0])
        right /= max(np.linalg.norm(right), 1e-9)
        up = np.cross(right, fwd)
        px = 2 * self.distance * math.tan(fovy / 2) / height   # world units per pixel at the target
        self.target += (-dx * right + dy * up) * px


def dpi_aware():
    """Windows: use real pixels (no blurry upscaling by display scaling)."""
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-m", "--model_path", required=True)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--fov", type=float, default=45.0, help="vertical, degrees")
    p.add_argument("--windowed", action="store_true", help="start in a window instead of full screen")
    p.add_argument("--scale", type=float, default=1.0, help="render resolution relative to the window")
    p.add_argument("--zoom_step", type=float, default=0.85, help="distance factor per wheel notch")
    a = p.parse_args()

    s = lt.load_state(Path(a.model_path, "lod_state.pth"))
    info_path = Path(a.model_path, "lod.json")
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    if "layout" in info:
        target, h = info["layout"]["target"], info["layout"]["h"]
    else:
        xyz = s["xyz"].cpu().numpy()
        target, h = xyz.mean(0), float(np.linalg.norm(xyz.max(0) - xyz.min(0)))
    radii = s["radii"]
    n_levels = len(radii)
    cam = Orbit(target, radii[0])
    fovy = math.radians(a.fov)
    pipe = lt.pipeline_params()
    bg = torch.zeros(3, device="cuda")
    level_colors = torch.tensor(PALETTE[np.arange(n_levels) % len(PALETTE)], device="cuda")[s["level"]]
    modes = ["blend", "finest"] + list(range(n_levels))
    st = {"mode": 0, "color": False, "bias": 1.0, "drag": None, "dirty": True, "shot": 0,
          "full": not a.windowed, "view_h": a.height, "frame": None, "photo": None}

    dpi_aware()
    root = tk.Tk()
    root.title("LOD viewer")
    root.configure(bg="black")
    label = tk.Label(root, bg="black", bd=0, highlightthickness=0, cursor="fleur")
    label.pack(fill="both", expand=True)

    def set_window_mode():
        root.attributes("-fullscreen", st["full"])
        if not st["full"]:
            root.geometry(f"{a.width}x{a.height}")
        st["dirty"] = True

    def zoom(notches, fine=False):
        step = a.zoom_step ** (0.25 if fine else 1.0)
        cam.distance = float(np.clip(cam.distance * step ** notches, 1e-3, 50 * radii[0]))
        st["dirty"] = True

    # ---- mouse
    def press(event, kind):
        st["drag"] = (kind, event.x, event.y)

    def release(_):
        st["drag"] = None

    def motion(event):
        if not st["drag"]:
            return
        kind, x0, y0 = st["drag"]
        win_h = max(label.winfo_height(), 1)
        if kind == "orbit":
            cam.yaw -= (event.x - x0) * 0.005
            cam.pitch = float(np.clip(cam.pitch + (event.y - y0) * 0.005, -1.5, 1.5))
        else:
            cam.pan(event.x - x0, event.y - y0, fovy, win_h)
        st["drag"] = (kind, event.x, event.y)
        st["dirty"] = True

    def wheel(event):
        if getattr(event, "num", None) in (4, 5):                  # X11
            notches = 1 if event.num == 4 else -1
        else:                                                    # Windows / macOS: +-120 per notch on Windows
            notches = event.delta / 120 if abs(event.delta) >= 120 else float(np.sign(event.delta))
        zoom(notches, fine=bool(event.state & 0x0001))           # wheel forward = zoom in

    label.bind("<ButtonPress-1>", lambda e: press(e, "orbit"))
    label.bind("<ButtonPress-2>", lambda e: press(e, "pan"))
    label.bind("<ButtonPress-3>", lambda e: press(e, "pan"))
    for b in ("<ButtonRelease-1>", "<ButtonRelease-2>", "<ButtonRelease-3>"):
        label.bind(b, release)
    label.bind("<Motion>", motion)
    root.bind_all("<MouseWheel>", wheel)
    root.bind_all("<Button-4>", wheel)
    root.bind_all("<Button-5>", wheel)
    root.bind("<Configure>", lambda e: st.update(dirty=True))

    # ---- keys
    def key(event):
        ch, sym = event.char, event.keysym
        if sym == "Escape" or ch == "x":
            root.destroy()
            return
        st["dirty"] = True
        if ch == "w":
            zoom(1)
        elif ch == "s":
            zoom(-1)
        elif ch == "v":
            st["full"] = not st["full"]
            set_window_mode()
        elif ch == "a":
            cam.yaw += 0.05
        elif ch == "d":
            cam.yaw -= 0.05
        elif ch == "r":
            cam.pitch = min(cam.pitch + 0.05, 1.5)
        elif ch == "f":
            cam.pitch = max(cam.pitch - 0.05, -1.5)
        elif ch == "m":
            st["mode"] = (st["mode"] + 1) % len(modes)
        elif ch == "c":
            st["color"] = not st["color"]
        elif ch == "[":
            st["bias"] *= 1.25
        elif ch == "]":
            st["bias"] /= 1.25
        elif ch.isdigit() and 1 <= int(ch) <= n_levels:
            cam.distance = radii[int(ch) - 1]
        elif ch == "p" and st["frame"] is not None:
            out = Path(a.model_path, f"viewer_{st['shot']}.png")
            cv2.imwrite(str(out), st["frame"][..., ::-1])
            print(f"saved {out}")
            st["shot"] += 1

    root.bind("<Key>", key)

    # ---- render loop
    def draw():
        win_w, win_h = label.winfo_width(), label.winfo_height()
        if win_w < 16 or win_h < 16:
            return
        W, H = max(16, int(win_w * a.scale)), max(16, int(win_h * a.scale))
        st["view_h"] = H
        focal = H / (2 * math.tan(fovy / 2))
        t0 = time.perf_counter()
        view = make_perspective_camera(cam.eye(), cam.target, W, H, fovy)
        mode = modes[st["mode"]]
        if mode == "blend":
            w = lt.blend_weights(s, view.camera_center, focal, st["bias"])
        elif mode == "finest":
            w = lt.finest_mask(s).float()
        else:
            w = lt.cut_weights(s, mode)
        gm, idx = lt.view_model(s, w)
        colors = level_colors[idx] if st["color"] else None
        img = render(view, gm, pipe, bg, override_color=colors)["render"]
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        frame = (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8).copy()   # RGB
        if (W, H) != (win_w, win_h):
            frame = cv2.resize(frame, (win_w, win_h), interpolation=cv2.INTER_LINEAR)

        lv = s["level"][idx]
        per_level = [int((lv == k).sum()) for k in range(n_levels)]
        blending = int(((w[idx] > lt.EPS_W) & (w[idx] < 0.999)).sum())
        lines = [f"mode {mode}   bias x{st['bias']:.2f}   colour by level {'on' if st['color'] else 'off'}",
                 f"distance {cam.distance:.2f} ({cam.distance / h:.2f} h)   level radii "
                 + " ".join(f"{r / h:.2f}" for r in radii) + " h",
                 f"drawn {len(idx)} / {s['xyz'].shape[0]}   in transition {blending}   {ms:.0f} ms   {W}x{H}",
                 "per level " + "  ".join(f"L{k}:{n}" for k, n in enumerate(per_level))]
        for i, text in enumerate(lines):
            y = 18 + 18 * i
            cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if st["color"]:
            fh = frame.shape[0]
            for k in range(n_levels):
                c = tuple(int(255 * v) for v in PALETTE[k % len(PALETTE)])
                cv2.rectangle(frame, (8 + 40 * k, fh - 24), (40 + 40 * k, fh - 8), c, -1)
                cv2.putText(frame, f"L{k}", (12 + 40 * k, fh - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (0, 0, 0), 1, cv2.LINE_AA)
        st["frame"] = frame
        st["photo"] = ImageTk.PhotoImage(Image.fromarray(frame))   # keep a reference, Tk does not
        label.configure(image=st["photo"])

    def tick():
        if st["dirty"]:
            st["dirty"] = False
            with torch.no_grad():
                draw()
        root.after(10, tick)

    set_window_mode()
    root.focus_force()
    root.after(50, tick)
    root.mainloop()


if __name__ == "__main__":
    main()
