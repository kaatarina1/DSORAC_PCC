"""Train a LOD state (lod_tree.py) without densification.

--mode cut --level k   renders cut(k) on the cameras of level k and trains only the Gaussians on level k
                       (new children); everything else is frozen, so coarser levels keep what they learnt
                       from farther away.
--mode blend           blend-aware fine-tune of the whole tree on the cameras of all levels. Each view is
                       rendered with the distance blend (lod_tree.blend_weights); with probability
                       --blend_prob the camera is treated as farther / closer by a random factor within its
                       level's transition band, so the in-between states are trained too.

python lod_train.py --state s1.pth --out_state s1.pth --sources <level_1 data> --levels 1 --scratch <dir> \
    --mode cut --level 1 --iterations 5000
"""
import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaussian-splatting"))

import numpy as np
import torch
from gaussian_renderer import render
from utils.general_utils import get_expon_lr_func
from utils.loss_utils import l1_loss, ssim

import lod_tree as lt

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except ImportError:
    FUSED_SSIM_AVAILABLE = False
try:
    from diff_gaussian_rasterization import SparseGaussianAdam  # noqa: F401
    SPARSE_ADAM_AVAILABLE = True
except ImportError:
    SPARSE_ADAM_AVAILABLE = False

# Same as arguments.OptimizationParams
LR = {"xyz": 0.00016, "xyz_final": 0.0000016, "f_dc": 0.0025, "f_rest": 0.0025 / 20,
      "opacity": 0.025, "scaling": 0.005, "rotation": 0.001}
LAMBDA_DSSIM = 0.2


def distance_scale(radii, level, prob):
    """Random factor for blend training: >1 moves the camera toward the coarser level, <1 toward the finer."""
    if random.random() >= prob or len(radii) < 2:
        return 1.0
    if level > 0:
        lo, hi = 0.0, math.log(radii[level - 1] / radii[level])
    else:
        lo, hi = math.log(radii[1] / radii[0]), 0.0
    return math.exp(random.uniform(lo, hi))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", required=True)
    p.add_argument("--out_state", required=True)
    p.add_argument("--sources", nargs="+", required=True, help="dataset folders (capture.js output)")
    p.add_argument("--levels", type=int, nargs="+", required=True, help="level of each source")
    p.add_argument("--scratch", required=True, help="folder for the cameras.json / input.ply Scene writes")
    p.add_argument("--mode", choices=["cut", "blend"], required=True)
    p.add_argument("--level", type=int, help="with --mode cut")
    p.add_argument("--iterations", type=int, default=5000)
    p.add_argument("--lr_scale", type=float, default=1.0)
    p.add_argument("--blend_prob", type=float, default=0.5)
    p.add_argument("--prune_opacity", type=float, default=0.005, help="drop trained leaves below this (cut mode)")
    p.add_argument("--data_device", default=None, help="default cuda for one source, cpu for several")
    p.add_argument("--ply", help="also export all Gaussians + lod.npz here")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    assert len(args.sources) == len(args.levels)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    s = lt.load_state(args.state)
    data_device = args.data_device or ("cuda" if len(args.sources) == 1 else "cpu")
    views = []
    for i, (src, lv) in enumerate(zip(args.sources, args.levels)):
        vs = lt.load_views(src, Path(args.scratch, f"scene_{i}"), s["sh_degree"], data_device)
        views += [(v, lv) for v in vs]
    print(f"{len(views)} cameras from {len(args.sources)} sources, {s['xyz'].shape[0]} Gaussians, mode {args.mode}")

    if args.mode == "cut":
        trainable = s["level"] == args.level
        fixed_w = lt.cut_weights(s, args.level)
    else:
        trainable = torch.ones_like(s["level"], dtype=torch.bool)
        fixed_w = None
    frozen = ~trainable
    print(f"trainable {int(trainable.sum())}, frozen {int(frozen.sum())}")

    for k in lt.PARAMS:
        s[k] = torch.nn.Parameter(s[k].detach().clone().requires_grad_(True))
    frozen_vals = {k: s[k].detach()[frozen].clone() for k in lt.PARAMS} if frozen.any() else None

    scale = args.lr_scale
    groups = [{"params": [s["xyz"]], "lr": LR["xyz"] * s["spatial_lr_scale"] * scale, "name": "xyz"}]
    groups += [{"params": [s[k]], "lr": LR[k] * scale, "name": k} for k in ("f_dc", "f_rest", "opacity", "scaling", "rotation")]
    optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)
    xyz_lr = get_expon_lr_func(lr_init=LR["xyz"] * s["spatial_lr_scale"] * scale,
                               lr_final=LR["xyz_final"] * s["spatial_lr_scale"] * scale,
                               lr_delay_mult=0.01, max_steps=args.iterations)
    pipe = lt.pipeline_params()

    stack, ema, ema_n = [], 0.0, 0.0
    for it in range(1, args.iterations + 1):
        optimizer.param_groups[0]["lr"] = xyz_lr(it)
        if not stack:
            stack = list(range(len(views)))
            random.shuffle(stack)
        view, lv = views[stack.pop()]

        if fixed_w is not None:
            w = fixed_w
        else:
            w = lt.blend_weights(s, view.camera_center, lt.camera_focal(view),
                                 distance_scale(s["radii"], lv, args.blend_prob))
        gm, idx = lt.view_model(s, w)
        bg = torch.rand(3, device="cuda")
        image = render(view, gm, pipe, bg, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]

        gt = view.original_image.cuda()
        if view.alpha_mask is not None:   # premultiplied GT over the same random background (as train.py)
            gt = gt + (1 - view.alpha_mask.cuda()) * bg[:, None, None]
        ssim_value = fused_ssim(image.unsqueeze(0), gt.unsqueeze(0)) if FUSED_SSIM_AVAILABLE else ssim(image, gt)
        loss = (1.0 - LAMBDA_DSSIM) * l1_loss(image, gt) + LAMBDA_DSSIM * (1.0 - ssim_value)
        loss.backward()

        with torch.no_grad():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if frozen_vals is not None:
                for k in lt.PARAMS:
                    s[k].data[frozen] = frozen_vals[k]
            ema = 0.4 * loss.item() + 0.6 * ema
            ema_n = 0.4 * len(idx) + 0.6 * ema_n
            if it % 500 == 0 or it == args.iterations:
                print(f"[lod_train {args.mode}] {it}/{args.iterations} loss {ema:.5f} drawn ~{ema_n:.0f}", flush=True)

    for k in lt.PARAMS:
        s[k] = s[k].detach()
    s["iteration"] = int(s["iteration"]) + args.iterations
    if args.mode == "cut" and args.prune_opacity > 0:
        n0 = s["xyz"].shape[0]
        weak = trainable & (torch.sigmoid(s["opacity"]).squeeze(1) < args.prune_opacity)
        s = lt.remove_leaves(s, weak)
        print(f"pruned {n0 - s['xyz'].shape[0]} transparent Gaussians on level {args.level}")
    lt.save_state(s, args.out_state)
    if args.ply:
        lt.export_ply(s, args.ply)
    info = lt.summary(s)
    lt.write_json(Path(args.out_state).with_suffix(".json"), info)
    print(info)


if __name__ == "__main__":
    main()
