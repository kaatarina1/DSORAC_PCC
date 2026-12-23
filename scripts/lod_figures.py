"""Schematic figures of the LOD construction for the paper, one file per panel.

    python scripts/lod_figures.py                 # English, -> docs/figures/
    python scripts/lod_figures.py --lang sl       # Slovenian labels

Writes lod_schedule, lod_round, lod_subtiles and lod_merge (.pdf/.svg/.png); fonts are Computer Modern. Only needs numpy and matplotlib.
All geometry is synthetic and only illustrates the method (docs/LOD.md); distances are not to scale.
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon, Rectangle, Arc, ConnectionPatch
from matplotlib.colors import LinearSegmentedColormap

# ---- colours (sequential blue ramp for levels, orange ramp for error, categorical for owners / subtiles)
LEVEL = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
ERR_CMAP = LinearSegmentedColormap.from_list("err", ["#fde3d6", "#f3a27c", "#eb6834", "#a8400f"])
OWNER = ["#1baf7a", "#6250d6", "#e87ba4"]
SUB = ["#2a78d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#d9d8d3"

TEXT = {
    "en": {
        "a": "(a) Level schedule: cameras move closer, point samples get denser",
        "level": "level", "main": "main hemisphere", "quad": "selected quadrants",
        "notscale": "not to scale",
        "every": "every {}th point",
        "sample": "point sample per level",
        "b": "(b) One round for level $k$: measure, assign, refine, train",
        "b1": "1  Measure", "b1s": "render level $k{-}1$ from the closer\ncameras of level $k$; error per point",
        "b2": "2  Assign", "b2s": "each point to the Gaussian\nthat contributes most",
        "b3": "3  Refine", "b3s": "worst Gaussian gets a child\nat every point it owns",
        "b4": "4  Train", "b4s": "only children are optimised,\nparents stay frozen",
        "pc": "parent $\\rightarrow$ children", "parent": "parent",
        "kcoarse": "Gaussian of level $k{-}1$", "kfine": "Gaussian of level $k$ (child)",
        "frozen": "frozen", "removed": "removed\n($\\alpha<0.005$)",
        "err": "error", "low": "low", "high": "high",
        "c": "(c) LOD tree", "cut": "cut(1)",
        "d": "(d) Distance blend along one path",
        "dist": "camera distance $d$ (log)", "w": "weight $w$",
        "far": "far", "near": "near",
        # tile figure
        "ta": "(a) Two neighbouring subtiles", "core": "core 125 m", "buf": "buffer 12.5 m",
        "win": "training window 150 m", "tb": "(b) Merge by roots (cross-section)",
        "A": "subtile A", "B": "subtile B", "merged": "merged",
        "keep": "root in own core: keep subtree", "drop": "root in buffer: drop subtree",
        "overlap": "overlap", "border": "core border",
    },
    "sl": {
        "a": "(a) Razpored ravni: kamere se približujejo, vzorec točk se zgoščuje",
        "level": "raven", "main": "glavna polsfera", "quad": "izbrani kvadranti",
        "notscale": "ni v merilu",
        "every": "vsaka {}. točka",
        "sample": "vzorec točk po ravneh",
        "b": "(b) En krog za raven $k$: merjenje, dodelitev, delitev, učenje",
        "b1": "1  Merjenje", "b1s": "raven $k{-}1$ izrišemo iz bližjih\nkamer ravni $k$; napaka na točko",
        "b2": "2  Dodelitev", "b2s": "vsako točko gaussovki,\nki k njej največ prispeva",
        "b3": "3  Delitev", "b3s": "najslabša gaussovka dobi otroka\nna vsaki svoji točki",
        "b4": "4  Učenje", "b4s": "optimiziramo samo otroke,\nstarši so zamrznjeni",
        "pc": "starš $\\rightarrow$ otroci", "parent": "starš",
        "kcoarse": "gaussovka ravni $k{-}1$", "kfine": "gaussovka ravni $k$ (otrok)",
        "frozen": "zamrznjeno", "removed": "odstranjena\n($\\alpha<0.005$)",
        "err": "napaka", "low": "nizka", "high": "visoka",
        "c": "(c) Drevo LOD", "cut": "rez(1)",
        "d": "(d) Prelivanje po eni poti",
        "dist": "razdalja kamere $d$ (log)", "w": "utež $w$",
        "far": "daleč", "near": "blizu",
        "ta": "(a) Podlisti: jedro in pas", "core": "jedro 125 m", "buf": "pas 12,5 m",
        "win": "učno okno 150 m", "tb": "(b) Združevanje po korenih (prerez)",
        "A": "podlist A", "B": "podlist B", "merged": "združeno",
        "keep": "koren v lastnem jedru: poddrevo ostane", "drop": "koren v pasu: poddrevo odstranimo",
        "overlap": "prekrivanje", "border": "meja jeder",
    },
}

mpl.rcParams.update({
    "font.family": "cmr10", "mathtext.fontset": "cm", "axes.unicode_minus": False,
    "axes.formatter.use_mathtext": True,
    "font.size": 7.5, "axes.titlesize": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "pdf.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
})


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_aspect("equal")


def terrain(x):
    return 0.10 * np.sin(2.6 * x) + 0.05 * np.sin(7.3 * x + 1.0) + 0.06 * (np.abs(x - 0.3) < 0.12)


def camera(ax, pos, target, color, size=0.16):
    """Frustum glyph: apex at the camera, opening toward the target."""
    d = np.subtract(target, pos); d = d / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    base = np.asarray(pos) + d * size
    ax.add_patch(Polygon([pos, base + n * size * 0.55, base - n * size * 0.55], closed=True,
                         fc=color, ec="white", lw=0.4, zorder=5))


# --------------------------------------------------------------------------------------------- figure 1
def panel_schedule(ax, axs, T, rng):
    clean(ax)
    radii = [3.35, 2.45, 1.6]          # schematic for 4h, 2h, h
    labels = ["$r_0=4h$", "$r_1=2h$", "$r_2=h$"]
    x = np.linspace(-1.25, 1.25, 400)
    ax.fill_between(x, terrain(x), -0.25, color="#efeee9", lw=0, zorder=1)
    ax.plot(x, terrain(x), color=MUTED, lw=0.8, zorder=2)
    for k, (r, lab) in enumerate(zip(radii, labels)):
        ax.add_patch(Arc((0, 0), 2 * r, 2 * r, theta1=8, theta2=172, color=LEVEL[k], lw=1.0, ls=(0, (3, 2))))
        n = [5, 7, 9][k]
        for a in np.radians(np.linspace(22, 158, n)):
            camera(ax, (r * np.cos(a), r * np.sin(a)), (0, 0), LEVEL[k], size=0.2)
    # final level: selected quadrants only (left one selected, right one not)
    ax.add_patch(Arc((-0.62, 0), 1.3, 1.3, theta1=10, theta2=170, color=LEVEL[3], lw=1.0, ls=(0, (3, 2))))
    for a in np.radians(np.linspace(30, 150, 5)):
        camera(ax, (-0.62 + 0.65 * np.cos(a), 0.65 * np.sin(a)), (-0.62, 0), LEVEL[3], size=0.14)
    # labels in a column on the right, with leader lines to the arcs
    anchors = [(radii[0], 38), (radii[1], 34), (radii[2], 30), None]
    texts = [f"{T['level']} 0: $r_0=4h$", f"{T['level']} 1: $r_1=2h$",
             f"{T['level']} 2: $r_2=h$\n({T['main']})", f"{T['level']} 3: $r_3=h/2$\n({T['quad']})"]
    for k, (anc, txt, ty) in enumerate(zip(anchors, texts, [3.0, 2.2, 1.35, 0.45])):
        xy = (anc[0] * np.cos(np.radians(anc[1])), anc[0] * np.sin(np.radians(anc[1]))) if anc else \
            (-0.62 + 0.65 * np.cos(np.radians(60)), 0.65 * np.sin(np.radians(60)))
        ax.annotate(txt, xy=xy, xytext=(3.75, ty), fontsize=8.5, color=INK, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=LEVEL[k], lw=0.6, shrinkA=2, shrinkB=1))
    ax.text(-3.55, 3.3, T["notscale"], color=MUTED, fontsize=8, fontfamily="cmti10")
    ax.set_xlim(-3.6, 6.7); ax.set_ylim(-0.3, 3.55)

    # point samples: nested pools, every s-th point of a shuffled cloud
    pts_x = rng.uniform(-1.25, 1.25, 1024)
    pts_y = terrain(pts_x) + rng.normal(0, 0.012, pts_x.size)
    clean(axs)
    sampling = [256, 64, 16, 4]
    for k, s in enumerate(sampling):
        off = (3 - k) * 0.62
        xs = np.linspace(-1.25, 1.25, 200)
        axs.plot(xs, terrain(xs) + off, color=GRID, lw=0.6)
        sel = np.arange(0, pts_x.size, s)
        axs.scatter(pts_x[sel], pts_y[sel] + off, s=[14, 8, 4, 1.6][k], color=LEVEL[k], lw=0, zorder=3)
        axs.text(1.38, off + 0.03, f"{T['level']} {k}\n{T['every'].format(s)}", fontsize=8, va="center",
                 color=INK2)
    axs.text(0, 2.35, T["sample"], ha="center", fontsize=8.5, color=INK2)
    axs.set_xlim(-1.3, 3.55); axs.set_ylim(-0.25, 2.5)


def gauss_patch(ax, mu, s, ang, k=1.25, **kw):
    e = Ellipse(mu, 2 * k * s[0], 2 * k * s[1], angle=ang, **kw)
    ax.add_patch(e)
    return e


def splat(ax, gaussians, ext, res=700, rings=(), aspect="equal"):
    """Draw Gaussians as what they are: soft blobs, opacity * exp(-1/2 Mahalanobis^2), alpha-composited.

    gaussians: list of (mu, (sx, sy), angle_deg, colour, opacity), drawn back to front."""
    x0, x1, y0, y1 = ext
    W = res; H = int(res * (y1 - y0) / (x1 - x0))
    X, Y = np.meshgrid(np.linspace(x0, x1, W), np.linspace(y0, y1, H))
    prem = np.zeros((H, W, 3)); A = np.zeros((H, W))
    for mu, s, ang, color, op in gaussians:
        a = np.radians(ang); c, sn = np.cos(a), np.sin(a)
        dx, dy = X - mu[0], Y - mu[1]
        u, v = (c * dx + sn * dy) / s[0], (-sn * dx + c * dy) / s[1]
        g = op * np.exp(-0.5 * (u * u + v * v))
        rgb = np.array(mpl.colors.to_rgb(color))
        prem = rgb * g[..., None] + prem * (1 - g[..., None])
        A = g + A * (1 - g)
    img = np.concatenate([prem / np.maximum(A, 1e-6)[..., None], A[..., None]], -1)
    ax.imshow(np.clip(img, 0, 1), extent=ext, origin="lower", interpolation="bilinear", zorder=1, aspect=aspect)
    for mu, s, ang, color, op in gaussians:          # iso-density rings at the given sigmas
        for k, lw in rings:
            gauss_patch(ax, mu, s, ang, k=k, fc="none", ec=color, lw=lw, alpha=0.9, zorder=2)


def centres(ax, G, color=INK2):
    ax.scatter([g[0][0] for g in G], [g[0][1] for g in G], marker="+", s=22, lw=0.8, color=color, zorder=4)


def panel_round(axes, T, rng):
    EXT = (-1.75, 1.75, -0.95, 1.08)
    COARSE, FINE = LEVEL[1], LEVEL[3]
    # coarse Gaussians of level k-1: centre, scales, angle
    G = [((-1.0, 0.0), (0.30, 0.22), 12), ((0.02, 0.04), (0.27, 0.24), -18), ((1.02, -0.03), (0.30, 0.21), 28)]
    P = np.c_[rng.uniform(-1.5, 1.5, 120), rng.uniform(-0.62, 0.62, 120)]
    HOT = np.array([0.12, 0.10])                       # where the coarse level is worst (some fine detail)
    P = np.r_[P, np.clip(HOT + rng.normal(0, 0.17, (30, 2)), [-1.5, -0.62], [1.5, 0.62])]
    # ownership: argmax log(alpha) - 0.5 Mahalanobis^2
    score = []
    for mu, s, ang in G:
        a = np.radians(ang); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        Si = R @ np.diag(1 / np.square(s)) @ R.T
        d = P - mu
        score.append(-0.5 * np.einsum("ni,ij,nj->n", d, Si, d))
    owner = np.argmax(score, 0)
    E = 0.03 + 0.27 * np.exp(-((P[:, 0] - HOT[0]) ** 2 + (P[:, 1] - HOT[1]) ** 2) / 0.10) + rng.uniform(0, 0.025, len(P))
    Ebar = np.array([E[owner == i].mean() for i in range(len(G))])
    worst = int(np.argmax(Ebar))
    own = P[owner == worst]
    d = np.sqrt(((own[:, None] - P[None]) ** 2).sum(-1)); d.sort(1)
    child_s = np.minimum(np.sqrt((d[:, 1:4] ** 2).mean(1)), max(G[worst][1])) * 0.32
    coarse = [(mu, s, ang, COARSE, 0.9) for mu, s, ang in G]
    RING = ((2.0, 0.6),)                               # one iso-density ring at 2 sigma
    others = [g for i, g in enumerate(coarse) if i != worst]

    def base(ax, title, sub):
        clean(ax)
        ax.set_xlim(EXT[0], EXT[1]); ax.set_ylim(EXT[2], EXT[3])
        ax.set_title(title, loc="left", fontsize=10.5, fontfamily="cmb10", pad=6)
        ax.text(-1.72, -1.02, sub, fontsize=9, color=INK2, va="top", linespacing=1.15)

    def parent_outline(ax):
        mu, s, ang = G[worst]
        gauss_patch(ax, mu, s, ang, k=2.6, fc="none", ec=COARSE, lw=0.9, ls=(0, (3, 2)), zorder=3)

    # 1 measure: coarse Gaussians rendered, error per point
    ax = axes[0]; base(ax, T["b1"], T["b1s"])
    splat(ax, coarse, EXT, rings=RING); centres(ax, G)
    sc = ax.scatter(P[:, 0], P[:, 1], c=E, cmap=ERR_CMAP, vmin=0, vmax=0.3, s=11, lw=0.4, ec="white", zorder=3)
    cax = ax.inset_axes([0.40, 0.03, 0.24, 0.035])      # error scale, centred below the Gaussians
    cb = plt.colorbar(sc, cax=cax, orientation="horizontal", ticks=[])
    cb.outline.set_visible(False)
    ax.text(0.385, 0.047, f"{T['err']}:  {T['low']}", transform=ax.transAxes, ha="right", va="center", fontsize=8.5, color=INK2)
    ax.text(0.655, 0.047, T["high"], transform=ax.transAxes, ha="left", va="center", fontsize=8.5, color=INK2)

    # 2 assign: each Gaussian tinted with its owner colour
    ax = axes[1]; base(ax, T["b2"], T["b2s"])
    splat(ax, [(mu, s, ang, OWNER[i], 0.6) for i, (mu, s, ang) in enumerate(G)], EXT, rings=RING); centres(ax, G)
    for i, (mu, s, ang) in enumerate(G):
        ax.text(mu[0], 0.84, f"$\\bar E$={Ebar[i]:.2f}", ha="center", fontsize=8.5,
                color=INK, fontfamily="cmb10" if i == worst else "cmr10")
        ax.text(mu[0], -0.82, "ABC"[i], ha="center", va="center", fontsize=9.5, color=OWNER[i], fontfamily="cmb10")
    ax.scatter(P[:, 0], P[:, 1], c=[OWNER[o] for o in owner], s=11, lw=0.4, ec="white", zorder=3)

    # 3 refine: parent replaced by small isotropic children at its points
    ax = axes[2]; base(ax, T["b3"], T["b3s"])
    children = [(p, (s, s), 0, FINE, 0.85) for p, s in zip(own, child_s)]
    splat(ax, others, EXT, rings=RING); splat(ax, children, EXT, rings=((1.5, 0.35),)); centres(ax, [G[i] for i in range(len(G)) if i != worst])
    parent_outline(ax)
    ax.text(G[worst][0][0], 0.99, T["pc"], ha="center", fontsize=9, color=INK)

    # 4 train: children change position, shape and opacity; one fades out and is removed
    ax = axes[3]; base(ax, T["b4"], T["b4s"])
    rm = int(np.argmin(np.abs(own[:, 0] - 0.45) + np.abs(own[:, 1] + 0.35)))
    trained = []
    for j, (p, s) in enumerate(zip(own, child_s)):
        if j == rm:
            continue
        trained.append((p + rng.normal(0, 0.025, 2), tuple(np.minimum(s * rng.uniform(0.6, 1.8, 2), 0.09)), rng.uniform(0, 180),
                        FINE, rng.uniform(0.45, 0.95)))
    splat(ax, others, EXT, rings=RING); splat(ax, trained, EXT, rings=((1.5, 0.35),)); centres(ax, [G[i] for i in range(len(G)) if i != worst])
    parent_outline(ax)
    for i, (mu, s, ang) in enumerate(G):
        if i != worst:
            ax.text(mu[0], mu[1] + 0.55, T["frozen"], ha="center", fontsize=8.5,
                    color=INK, fontfamily="cmti10")
    ax.scatter(*own[rm], marker="x", s=14, color=MUTED, lw=0.9, zorder=4)
    ax.annotate(T["removed"], xy=own[rm], xytext=(1.25, -0.72), fontsize=8.5, color=INK2, ha="center",
                va="center", linespacing=1.0, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5),
                bbox=dict(fc="white", ec="none", pad=0.5))
    ax.text(G[worst][0][0], 0.99, T["frozen"] + " (" + T["parent"] + ")",
            ha="center", fontsize=9, color=INK2, fontfamily="cmti10")

    for a, b in [(axes[0], axes[1]), (axes[2], axes[3])]:
        b.figure.add_artist(ConnectionPatch((1.0, 0.5), (0.0, 0.5), "axes fraction", "axes fraction", axesA=a, axesB=b,
                                            arrowstyle="-|>", color=MUTED, lw=0.8, mutation_scale=8))


def save(fig, out, name):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def figure_construction(T, out):
    """lod_schedule: cameras and point samples per level; lod_round: the four steps of one level."""
    rng = np.random.default_rng(3)
    fig = plt.figure(figsize=(7.1, 2.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.95, 1], wspace=0.02, left=0.01, right=0.99, top=0.99, bottom=0.01)
    panel_schedule(fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), T, rng)
    save(fig, out, "lod_schedule")

    fig = plt.figure(figsize=(7.1, 4.9))
    gs = fig.add_gridspec(2, 2, wspace=0.10, hspace=0.36, left=0.01, right=0.99, top=0.95, bottom=0.07)
    panel_round([fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)], T, rng)
    save(fig, out, "lod_round")


# --------------------------------------------------------------------------------------------- figure 2
def figure_tile(T, out):
    rng = np.random.default_rng(7)
    FS = 10                                 # label font size
    a, b = 125, 12.5
    cores = {"A": (0, a), "B": (a, 2 * a)}
    lab = dict(fc="white", ec="none", pad=1)

    # (a) top view: grid of cores, subtile A (blue) and its neighbour B (red), both with their training windows
    fig, ax = plt.subplots(figsize=(2.6, 2.6)); clean(ax)
    for i in range(3):
        for j in range(3):
            ax.add_patch(Rectangle((i * a, j * a), a, a, fc="#f5f4f0", ec=GRID, lw=0.8, zorder=0))
    ax.add_patch(Rectangle((a - b, a - b), a + 2 * b, a + 2 * b, fc=GRID, alpha=0.0, lw=0))
    for n, c in zip("AB", SUB):
        lo, _ = cores[n]
        ax.add_patch(Rectangle((lo - b, a - b), a + 2 * b, a + 2 * b, fc=c, alpha=0.08, ec=c, lw=1.0,
                               ls=(0, (3, 2)), zorder=1))
        ax.add_patch(Rectangle((lo, a), a, a, fc=c, alpha=0.22, ec=c, lw=1.4, zorder=2))
        ax.text(lo + a / 2, 1.5 * a + 14, n, ha="center", va="center", fontsize=15, color=c, fontfamily="cmb10", zorder=3)
        ax.text(lo + a / 2, 1.5 * a - 22, T["core"].replace(" ", "\n", 1), ha="center", va="center", fontsize=FS, color=INK, zorder=3)
    ax.annotate(T["buf"], xy=(2 * a + b / 2, 1.75 * a), xytext=(2.4 * a, 2.55 * a), fontsize=FS, color=INK2,
                ha="center", va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6), bbox=dict(fc="#f5f4f0", ec="none", pad=1))
    ax.annotate(T["win"], xy=(0.5 * a, a - b), xytext=(1.1 * a, 0.45 * a), fontsize=FS, color=INK2,
                ha="center", va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6), bbox=dict(fc="#f5f4f0", ec="none", pad=1))
    ax.set_xlim(-5, 3 * a + 5); ax.set_ylim(-5, 3 * a + 5)
    save(fig, out, "lod_subtiles")

    # (b) cross-section with the two neighbours
    fig, ax2 = plt.subplots(figsize=(4.6, 2.9))
    for s in ax2.spines.values():
        s.set_visible(False)
    ax2.set_yticks([])
    rows = {"A": 2.0, "B": 0.9, "M": -0.25}
    for n, c in zip("AB", SUB):
        y = rows[n]; lo, hi = cores[n]
        ax2.add_patch(Rectangle((lo - b, y - 0.42), hi - lo + 2 * b, 0.84, fc=c, alpha=0.08, ec=c, lw=0.8, ls=(0, (3, 2))))
        ax2.add_patch(Rectangle((lo, y - 0.42), hi - lo, 0.84, fc=c, alpha=0.18, ec="none"))
        ax2.text(-80, y, T[n], ha="left", va="center", fontsize=FS, color=c, fontfamily="cmb10")
    ax2.text(-80, rows["M"], T["merged"], ha="left", va="center", fontsize=FS, color=INK, fontfamily="cmb10")
    ax2.axvspan(a - b, a + b, color=GRID, alpha=0.35, lw=0, zorder=0)
    ax2.axvline(a, color=INK2, lw=0.8, zorder=1)
    ax2.text(a, 2.62, T["border"], ha="center", fontsize=FS, color=INK2, bbox=lab, zorder=6)
    ax2.text(a, -0.95, T["overlap"], ha="center", fontsize=FS, color=INK2, bbox=lab, zorder=6)

    def subtree(x0, y, color, kept, spread=9):
        kids = x0 + np.array([-1, 0, 1]) * spread * rng.uniform(0.7, 1.0)
        ky = y - 0.28
        for kx in kids:
            ax2.plot([x0, kx], [y + 0.18, ky], color=color if kept else MUTED, lw=0.7, alpha=1 if kept else 0.6)
            ax2.scatter(kx, ky, s=9, color=color if kept else "white", ec=color if kept else MUTED, lw=0.6, zorder=3)
        ax2.scatter(x0, y + 0.18, s=38, color=color if kept else "white", ec=color if kept else MUTED, lw=0.9, zorder=4)
        if not kept:
            ax2.scatter(x0, y + 0.18, s=32, marker="x", color=MUTED, lw=0.9, zorder=5)
        return kids

    # roots spread over each window; one root of A sits close to the border so its children cross it
    merged = []
    for n, roots, c in [("A", [-6, 20, 48, 76, 102, 119, 131], SUB[0]), ("B", [118, 131, 158, 186, 214, 240, 256], SUB[1])]:
        lo, hi = cores[n]
        for xr in roots:
            kept = lo <= xr < hi
            kids = subtree(xr, rows[n], c, kept)
            if kept:
                merged.append((xr, kids, c))
    y = rows["M"]
    for xr, kids, c in merged:
        for kx in kids:
            ax2.plot([xr, kx], [y + 0.18, y - 0.28], color=c, lw=0.7)
            ax2.scatter(kx, y - 0.28, s=9, color=c, lw=0, zorder=3)
        ax2.scatter(xr, y + 0.18, s=38, color=c, zorder=4)
    ax2.set_xticks([0, a, 2 * a]); ax2.set_xticklabels(["0", "125 m", "250 m"], fontsize=FS)
    ax2.tick_params(length=0)
    ax2.set_xlim(-82, 2 * a + 20); ax2.set_ylim(-1.05, 2.75)

    save(fig, out, "lod_merge")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lang", choices=["en", "sl"], default="en")
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "docs" / "figures"))
    args = p.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    T = TEXT[args.lang]
    figure_construction(T, out)
    figure_tile(T, out)
    print(f"written to {out}")
