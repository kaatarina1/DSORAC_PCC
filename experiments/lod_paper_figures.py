"""Paper figures for the tile LOD model (top-down orthographic views, compared with the orthophoto).

fig_lod_zoom.pdf    nested zoom sequence (whole tile -> mid -> close), columns
                    orthophoto | point cloud | finest | LOD (blend) | LOD levels,
                    Gaussian / point counts and bpp bottom-left, PSNR / LPIPS vs the orthophoto bottom-right
fig_lod_scales.pdf  bpp, PSNR and LPIPS vs metres per pixel for finest and LOD (from <model>/ortho_scales/summary.csv,
                    so run experiments.lod_ortho_scales first)
fig_lod_seams.pdf   close-up of a corner where four 125 m subtiles meet: orthophoto | LOD | LOD + subtile borders |
                    LOD levels + borders

Text uses Computer Modern (matplotlib mathtext, no LaTeX installation needed).

python -m experiments.lod_paper_figures D:/Katarina/GKOT_394_88_tiles/output/GKOT_394_88_lod_sh3_ft40k --ortho D:/Katarina/POF_394_88.tif
Optional: --center E N (local metres, centre of the close patch; default: most textured 125 m window),
          --seam E N (subtile corner, default tile centre), --seam_side 100
"""
import csv
import json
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
from experiments.lod_ortho_scales import (read_ortho, crop, lidar_raster, raster_patch, load_rgb, DIHEDRAL, F_REF,
                                          compute_metrics)

Image.MAX_IMAGE_PIXELS = None

# sequential (ordinal) ramp for the levels, coarse = light, fine = dark
LEVEL_COLORS = ["#b3d4ee", "#5b9bd5", "#2a5ea8", "#0b1f4f"]
C_LOD, C_FINEST = "#2a6fdb", "#e0782f"
BOX_COLOR = "#ffd400"
SUBTILE = 125.0


def setup_fonts():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def hex_rgb(h):
    return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def fmt_count(n):
    if n >= 1e6:
        return rf"${n / 1e6:.2f}\,$M"
    if n >= 1e3:
        return rf"${n / 1e3:.0f}\,$k"
    return rf"${n:.0f}$"


def patch(pid, e_c, n_c, side, width, lo, hi):
    """Square patch of side metres centred at (e_c, n_c), shifted to stay inside [lo, hi]."""
    e0 = float(np.clip(e_c - side / 2, lo, hi - side))
    n0 = float(np.clip(n_c - side / 2, lo, hi - side))
    return {"id": pid, "side": side, "width": width, "height": width, "e0": e0, "e1": e0 + side, "n0": n0, "n1": n0 + side}


def most_textured(ortho, oe0, on1, gsd, origin, lo, hi, side, step=25.0):
    """Centre of the side x side window with the highest gradient energy of the orthophoto (1 m grid)."""
    span = hi - lo
    n = int(round(span))
    e0, n1 = lo + origin[0], hi + origin[1]
    box = ((e0 - oe0) / gsd, (on1 - n1) / gsd, (e0 + span - oe0) / gsd, (on1 - n1 + span) / gsd)
    box = (max(box[0], 0), max(box[1], 0), min(box[2], ortho.size[0]), min(box[3], ortho.size[1]))
    g =np.asarray(ortho.convert("L").resize((n, n), Image.BOX, box=box), np.float32)
    energy = np.abs(np.diff(g, axis=0))[:, :-1] + np.abs(np.diff(g, axis=1))[:-1]
    ii = np.pad(energy, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    best, s = None, int(side)
    for r in np.arange(0, n - s - 1, step).astype(int):
        for c in np.arange(0, n - s - 1, step).astype(int):
            v = ii[r + s, c + s] - ii[r, c + s] - ii[r + s, c] + ii[r, c]
            if best is None or v > best[0]:
                best = (v, c, r)
    _, c, r = best
    return lo + c + side / 2, hi - r - side / 2     # (E, N) local; row 0 is north


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ortho", required=True)
    ap.add_argument("--out", help="default <model>/paper_figures")
    ap.add_argument("--center", nargs=2, type=float, help="E N (local m) of the close patch")
    ap.add_argument("--seam", nargs=2, type=float, help="E N (local m) of a subtile corner")
    ap.add_argument("--seam_side", type=float, default=100.0)
    ap.add_argument("--sh_degree", type=int, default=3)
    ap.add_argument("--scales_dir", help="lod_ortho_scales output (default <model>/ortho_scales)")
    a = ap.parse_args()

    model = Path(a.model)
    info = json.loads((model / "lod.json").read_text())
    out = Path(a.out or model / "paper_figures")
    (out / "gt").mkdir(parents=True, exist_ok=True)
    origin, frame = info["origin"], info["frame"]
    floats = gaussian_bytes(a.sh_degree)

    ortho, oe0, on1, gsd = read_ortho(a.ortho)
    ow, oh = ortho.size
    hdr = laspy.open(info["las"]).header
    lo = round(max(hdr.mins[0], hdr.mins[1], oe0 - origin[0], on1 - oh * gsd - origin[1]))
    hi = round(min(hdr.maxs[0], hdr.maxs[1], oe0 + ow * gsd - origin[0], on1 - origin[1]))

    # nested patches: whole tile -> 354 m -> 125 m, all around the most textured 125 m window
    ce, cn = a.center or most_textured(ortho, oe0, on1, gsd, origin, lo, hi, 125)
    p_close = patch("close", ce, cn, 125, 781, lo, hi)
    pc = ((p_close["e0"] + p_close["e1"]) / 2, (p_close["n0"] + p_close["n1"]) / 2)
    rows = [patch("whole", (lo + hi) / 2, (lo + hi) / 2, hi - lo, 512, lo, hi),
            patch("mid", *pc, 354, 1024, lo, hi), p_close]
    se, sn = a.seam or (round((lo + hi) / 2 / SUBTILE) * SUBTILE,) * 2
    seam = patch("seam", se, sn, a.seam_side, 1024, lo, hi)
    patches = rows + [seam]
    print(f"close patch centre E {pc[0]:.0f} N {pc[1]:.0f} (local m), seam corner E {se:.0f} N {sn:.0f}")

    print("rasterising the LiDAR points ...")
    l_img, l_mask, (pe, pn) = lidar_raster(info["las"], origin, oe0, on1, gsd, (oh, ow))
    for p in patches:
        e0, e1 = p["e0"] + origin[0], p["e1"] + origin[0]
        n0, n1 = p["n0"] + origin[1], p["n1"] + origin[1]
        box = ((e0 - oe0) / gsd, (on1 - n1) / gsd, (e1 - oe0) / gsd, (on1 - n0) / gsd)
        box = (max(box[0], 0), max(box[1], 0), min(box[2], ow), min(box[3], oh))
        size = (p["width"], p["height"])
        crop(ortho, box, size).save(out / "gt" / f"ortho_{p['id']}.png")
        rgb, m = raster_patch(l_img, l_mask, box, size)
        Image.fromarray((rgb.clip(0, 1) * 255).round().astype(np.uint8)).save(out / "gt" / f"pc_{p['id']}.png")
        p["points"] = int(((pe >= e0) & (pe < e1) & (pn >= n0) & (pn < n1)).sum())
        p["gsd"] = p["side"] / p["width"]
        p["x0"], p["x1"] = p["e0"] - frame["cx"], p["e1"] - frame["cx"]
        p["z0"], p["z1"] = -(p["n1"] - frame["cy"]), -(p["n0"] - frame["cy"])
    del l_img, l_mask, pe, pn

    modes = ["finest", "blend", "levels"]
    spec = {"model": str(model), "out": str(out / "renders"), "modes": modes, "sh_degree": a.sh_degree,
            "level_colors": [hex_rgb(c) for c in LEVEL_COLORS[:len(info["radii"])]],
            "patches": [{k: p[k] for k in ("id", "x0", "x1", "z0", "z1", "width", "height")} for p in patches]}
    spec_txt = json.dumps(spec, indent=1)
    done = out / "renders" / "counts.json"
    if not (done.exists() and (out / "spec.json").exists() and (out / "spec.json").read_text() == spec_txt):
        (out / "spec.json").write_text(spec_txt)
        run_in_gs_env(GS_UTILS / "lod_ortho_render.py", out / "spec.json")
    counts = json.loads((out / "renders" / "counts.json").read_text())

    scales_dir = Path(a.scales_dir) if a.scales_dir else model / "ortho_scales"
    res = scales_dir / "results.json"
    orient = json.loads(res.read_text())["orientation"] if res.exists() else "rot180"
    fix = DIHEDRAL[orient]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lp = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device)
    for p in patches:
        p["img"] = {"ortho": load_rgb(out / "gt" / f"ortho_{p['id']}.png"), "pc": load_rgb(out / "gt" / f"pc_{p['id']}.png")}
        ones = np.ones(p["img"]["ortho"].shape[:2], np.float32)
        p["metrics"], p["gauss"], p["bpp"] = {}, {}, {}
        for m in modes:
            p["img"][m] = np.ascontiguousarray(fix(load_rgb(out / "renders" / m / f"{p['id']}.png")))
            c = counts[m][p["id"]]["in_patch"]
            p["gauss"][m], p["bpp"][m] = c, c * floats * 32 / max(p["points"], 1)
            if m != "levels":
                p["metrics"][m] = compute_metrics(p["img"][m], p["img"]["ortho"], ones, lp, device)
        print(f"{p['id']}: {p['side']:.0f} m, {p['gsd']:.2f} m/px, {p['points']} points | " + " | ".join(
            f"{m} {p['gauss'][m]} G {p['bpp'][m]:.1f} bpp PSNR {p['metrics'][m]['PSNR']:.2f} LPIPS {p['metrics'][m]['LPIPS']:.3f}"
            for m in ("finest", "blend")))
    (out / "figure_values.json").write_text(json.dumps(
        [{k: v for k, v in p.items() if k != "img"} for p in patches], indent=1))

    setup_fonts()
    fig_zoom(rows, info, out / "fig_lod_zoom.pdf")
    fig_seams(seam, info, out / "fig_lod_seams.pdf")
    summary = scales_dir / "summary.csv"
    if summary.exists():
        fig_scales(summary, info, out / "fig_lod_scales.pdf")
    else:
        print(f"{summary} missing: run experiments.lod_ortho_scales first for fig_lod_scales")
    print(f"figures in {out}")


# ------------------------------------------------------------------ figures

IMG_FONTS = {"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5}
CORNER_SIZE = 6.3
BELOW_SIZE = 6


def corner(ax, text, where, size=CORNER_SIZE):
    x, ha = (0.02, "left") if where.endswith("left") else (0.98, "right")
    y, va = (0.02, "bottom") if where.startswith("bottom") else (0.98, "top")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, color="black", fontsize=size, linespacing=1.1,
            bbox=dict(boxstyle="square,pad=0.22", fc="white", ec="none", alpha=1.0))


def show(ax, img):
    ax.imshow(np.clip(img, 0, 1), interpolation="lanczos")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)


def footprint(ax, p, q, **kw):
    """Draw patch q's footprint on the north-up image of patch p."""
    from matplotlib.patches import Rectangle
    sx, sy = p["width"] / p["side"], p["height"] / p["side"]
    ax.add_patch(Rectangle(((q["e0"] - p["e0"]) * sx - 0.5, (p["n1"] - q["n1"]) * sy - 0.5),
                           (q["e1"] - q["e0"]) * sx, (q["n1"] - q["n0"]) * sy, fill=False, **kw))


def subtile_lines(ax, p, **kw):
    sx = p["width"] / p["side"]
    for e in np.arange(np.ceil(p["e0"] / SUBTILE), np.floor(p["e1"] / SUBTILE) + 1) * SUBTILE:
        ax.axvline((e - p["e0"]) * sx - 0.5, **kw)
    for n in np.arange(np.ceil(p["n0"] / SUBTILE), np.floor(p["n1"] / SUBTILE) + 1) * SUBTILE:
        ax.axhline((p["n1"] - n) * sx - 0.5, **kw)


def count_text(p, m):
    return f"{fmt_count(p['gauss'][m])} Gaussians, " + rf"${p['bpp'][m]:.0f}$ bpp"


def below(ax, text):
    ax.text(0.5, -0.02, text, transform=ax.transAxes, ha="center", va="top", fontsize=BELOW_SIZE)


def metric_text(p, m):
    q = p["metrics"][m]
    return rf"PSNR ${q['PSNR']:.2f}$" + "\n" + rf"LPIPS ${q['LPIPS']:.3f}$"


def level_bar(fig, top_ax, bottom_ax, n_levels, label=None):
    """Discrete colour bar of the LOD levels right of the image grid, as tall as the images; coarse (0) on top.
    The label is rotated to read top -> bottom, the same direction as coarse -> fine on the bar."""
    import matplotlib as mpl
    fig.canvas.draw()
    t, b = top_ax.get_position(), bottom_ax.get_position()
    cax = fig.add_axes([t.x1 + 0.012, b.y0, 0.016, t.y1 - b.y0])
    cmap = mpl.colors.ListedColormap(LEVEL_COLORS[:n_levels])
    norm = mpl.colors.BoundaryNorm(np.arange(n_levels + 1), n_levels)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=np.arange(n_levels) + 0.5)
    cb.set_ticklabels([str(k) for k in range(n_levels)])
    cb.ax.invert_yaxis()
    cb.ax.tick_params(length=0, labelsize=IMG_FONTS["font.size"])
    cb.outline.set_linewidth(0.4)
    cb.set_label(label or r"LOD level (coarse $\rightarrow$ fine)", fontsize=IMG_FONTS["axes.labelsize"],
                 rotation=270, labelpad=10)


def fig_zoom(rows, info, path):
    import matplotlib.pyplot as plt
    cols = [("ortho", "Orthophoto"), ("pc", "Point cloud"), ("finest", "Finest level"),
            ("blend", "LOD (ours)"), ("levels", "LOD levels")]
    with plt.rc_context(IMG_FONTS):
        fig, axes = plt.subplots(len(rows), len(cols), figsize=(7.0, 4.15),
                                 gridspec_kw=dict(wspace=0.03, hspace=0.14))
        for r, p in enumerate(rows):
            for c, (key, title) in enumerate(cols):
                ax = axes[r, c]
                show(ax, p["img"][key])
                if r == 0:
                    ax.set_title(title, pad=4)
                if c == 0:
                    ax.set_ylabel(rf"${p['side']:.0f}$ m" + "\n" + rf"${p['gsd']:.2f}$ m/px", labelpad=4)
                if r + 1 < len(rows):
                    footprint(ax, p, rows[r + 1], ec=BOX_COLOR, lw=1.1)
                if key == "pc":
                    below(ax, f"{fmt_count(p['points'])} points")
                elif key in ("finest", "blend"):
                    below(ax, count_text(p, key))
                    corner(ax, metric_text(p, key), "bottom right")
        fig.subplots_adjust(left=0.075, right=0.89, top=0.94, bottom=0.05)
        level_bar(fig, axes[0, -1], axes[-1, -1], len(info["radii"]))
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
        fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


def fig_seams(p, info, path):
    import matplotlib.pyplot as plt
    with plt.rc_context(IMG_FONTS):
        fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.05), gridspec_kw=dict(wspace=0.03))
        line = dict(color=BOX_COLOR, lw=1.1, ls=(0, (4, 3)))
        for ax, key, title, borders in zip(axes, ["ortho", "blend", "blend", "levels"],
                                           ["Orthophoto", "LOD (ours)", "LOD + borders", "Levels + borders"],
                                           [False, False, True, True]):
            show(ax, p["img"][key])
            ax.set_title(title, pad=4)
            if borders:
                subtile_lines(ax, p, **line)
        below(axes[1], count_text(p, "blend"))
        corner(axes[1], metric_text(p, "blend"), "bottom right")
        axes[0].set_ylabel(rf"${p['side']:.0f}$ m" + "\n" + rf"${p['gsd']:.2f}$ m/px", labelpad=4)
        fig.subplots_adjust(left=0.07, right=0.89, top=0.87, bottom=0.1)
        level_bar(fig, axes[-1], axes[-1], len(info["radii"]), label="LOD level")
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
        fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


def fig_scales(summary_csv, info, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
    rows = list(csv.DictReader(open(summary_csv)))
    series = {}
    for r in rows:
        if r["mode"] in ("finest", "blend"):
            series.setdefault(r["mode"], []).append({k: float(r[k]) for k in ("gsd", "bpp", "PSNR_ortho", "LPIPS_ortho")})
    style = {"finest": dict(color=C_FINEST, label="Finest level"), "blend": dict(color=C_LOD, label="LOD (ours)")}
    panels = [("bpp", "bits per point (bpp)", True), ("PSNR_ortho", "PSNR vs orthophoto (dB)", False),
              ("LPIPS_ortho", r"LPIPS vs orthophoto ($\downarrow$)", False)]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25))
    level_gsd = [r / F_REF for r in info["radii"]]
    for ax, (key, label, logy) in zip(axes, panels):
        for mode in ("finest", "blend"):
            s = sorted(series[mode], key=lambda d: d["gsd"])
            ax.plot([d["gsd"] for d in s], [d[key] for d in s], lw=2, marker="o", ms=4,
                    mec="white", mew=0.8, **style[mode])
        ax.set_xscale("log")
        ticks = [2, 1, 0.5, 0.25, 0.16]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FixedFormatter([rf"${t:g}$" for t in ticks]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        if logy:
            ax.set_yscale("log")
        ax.invert_xaxis()   # zooming in to the right
        ax.set_xlabel(r"metres per pixel (zoom in $\rightarrow$)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for k, g in enumerate(level_gsd):
            ax.axvline(g, color="0.55", lw=0.6, ls=":", zorder=0)
            ax.text(g, 1.0, f"L{k}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6, color="0.35")
    axes[0].legend(frameon=False, loc="center left")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
