"""Replace the worst Gaussians of a 3DGS checkpoint by children at the points they own (the LOD refine step,
gaussian_splatting_utils/lod_refine.py, applied to a flat model). Alternative to add_gaussians.py.

Every pool point (points seen by the training cameras, with their projected error) is given to the Gaussian that
contributes most to it (opacity * exp(-d^2 / 2), d = Mahalanobis distance, among the nearest centres). Gaussians
with the highest mean point error are removed and each is replaced by up to --max_children new Gaussians at a
random subset of the points it owned, so the children cover the parent's whole footprint. Parents are taken in
order of mean error until the net growth (children - parents) reaches --budget.

  python replace_gaussians.py --checkpoint chkpnt.pth --out_checkpoint chkpnt.pth --ply point_cloud.ply \
      --points points.npy --colors colors.npy --pool_error pool_error.npz --budget 400000
"""
import argparse
import json

import numpy as np
import torch
from scipy.spatial import cKDTree

from checkpoint_io import save_ply
from lod_refine import assign_owner

C0 = 0.28209479177387814   # SH band-0 constant, same as utils/sh_utils.RGB2SH


def choose_parents(mean_e, cnt, budget, max_children, min_points):
    """Parents in order of mean error until sum(children - 1) >= budget."""
    el = np.where(cnt >= min_points)[0]
    el = el[np.argsort(-mean_e[el])]
    n_child = np.minimum(cnt[el], max_children)
    net = np.cumsum(n_child - 1)
    n = int(np.searchsorted(net, budget) + 1) if budget > 0 else 0
    n = min(n, len(el))
    return el[:n], n_child[:n], el


def pick_children(owner, parents, n_child, rng):
    """For every parent a random subset of n_child of the pool points it owns. Returns pool rows and their parents."""
    quota = np.zeros(owner.max() + 1, dtype=np.int64)
    quota[parents] = n_child
    rows = np.where(quota[owner] > 0)[0]
    o = owner[rows]
    order = np.lexsort((rng.random(len(rows)), o))     # by owner, random inside each owner
    rows, o = rows[order], o[order]
    start = np.searchsorted(o, o, side="left")
    rank = np.arange(len(o)) - start
    take = rank < quota[o]
    return rows[take], o[take]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out_checkpoint", required=True)
    p.add_argument("--ply")
    p.add_argument("--points", required=True)
    p.add_argument("--colors", required=True)
    p.add_argument("--pool_error", required=True, help="npz with pool (rows of points.npy) and error (per pool point)")
    p.add_argument("--budget", type=int, required=True, help="net number of Gaussians to add (children - parents)")
    p.add_argument("--max_children", type=int, default=8)
    p.add_argument("--min_points", type=int, default=2, help="a parent must own at least this many seen pool points")
    p.add_argument("--init_opacity", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stats", help="write a json with what was replaced")
    args = p.parse_args()

    model_params, iteration = torch.load(args.checkpoint)
    model_params = list(model_params)
    dev = model_params[1].device
    n = model_params[1].shape[0]

    if args.budget <= 0:
        print("budget 0, nothing to replace")
        return

    d = np.load(args.pool_error)
    pool, E = d["pool"].astype(np.int64), d["error"].astype(np.float64)
    pts = np.load(args.points, mmap_mode="r")
    cols = np.load(args.colors, mmap_mode="r")
    P_pool = np.asarray(pts[pool], dtype=np.float32)

    s = {"xyz": model_params[1].detach(), "scaling": model_params[4].detach(),
         "rotation": model_params[5].detach(), "opacity": model_params[6].detach()}
    owner = assign_owner(s, np.arange(n), P_pool)

    cnt = np.bincount(owner, minlength=n)
    mean_e = np.bincount(owner, weights=E, minlength=n) / np.maximum(cnt, 1)
    parents, n_child, eligible = choose_parents(mean_e, cnt, args.budget, args.max_children, args.min_points)
    rng = np.random.default_rng(args.seed)
    rows, child_par = pick_children(owner, parents, n_child, rng)
    print(f"{n} Gaussians, {len(eligible)} own >= {args.min_points} pool points; replacing {len(parents)} "
          f"(mean error {mean_e[parents].mean():.4g}, all eligible {mean_e[eligible].mean():.4g}) "
          f"by {len(rows)} children, net {len(rows) - len(parents)} (budget {args.budget})")

    # ---- remove the parents
    keep = torch.ones(n, dtype=torch.bool, device=dev)
    keep[torch.from_numpy(parents).to(dev)] = False
    max_scale_par = torch.exp(model_params[4]).max(1).values.detach().cpu().numpy()[child_par]
    for i in range(1, 10):
        model_params[i] = model_params[i][keep]
    for st in model_params[10]["state"].values():
        st["exp_avg"] = st["exp_avg"][keep]
        st["exp_avg_sq"] = st["exp_avg_sq"][keep]

    # ---- add the children (same init as add_gaussians.py, scale clipped to the parent's largest axis)
    new_xyz = P_pool[rows]
    new_rgb = np.asarray(cols[pool[rows]], dtype=np.float32)
    old_xyz = model_params[1].detach().cpu().numpy()
    dist, _ = cKDTree(np.vstack([old_xyz, new_xyz])).query(new_xyz, k=4, workers=-1)
    scale = np.sqrt(np.clip((dist[:, 1:] ** 2).mean(1), 1e-7, None))
    scale = np.minimum(scale, max_scale_par)
    scales = np.repeat(np.log(scale)[:, None], 3, axis=1)

    m = len(rows)
    f = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float().to(dev)
    po = args.init_opacity
    new = {
        1: f(new_xyz),
        2: f((new_rgb - 0.5) / C0)[:, None, :],
        3: torch.zeros((m, *model_params[3].shape[1:]), device=dev),
        4: f(scales),
        5: torch.tensor([1.0, 0, 0, 0], device=dev).repeat(m, 1),
        6: torch.full((m, 1), float(np.log(po / (1 - po))), device=dev),
    }
    for i, v in new.items():
        model_params[i] = torch.nn.Parameter(torch.cat([model_params[i].detach(), v], 0).requires_grad_(True))
    for i in (7, 8, 9):
        old = model_params[i]
        model_params[i] = torch.cat([old, torch.zeros((m, *old.shape[1:]), dtype=old.dtype, device=old.device)])
    for g in model_params[10]["state"].values():
        for key in ("exp_avg", "exp_avg_sq"):
            t = g[key]
            g[key] = torch.cat([t, torch.zeros((m, *t.shape[1:]), dtype=t.dtype, device=t.device)])

    torch.save((tuple(model_params), iteration), args.out_checkpoint)
    total = model_params[1].shape[0]
    print(f"removed {len(parents)}, added {m}, total {n} -> {total}")
    if args.ply:
        save_ply(args.ply, model_params[1], model_params[2], model_params[3], model_params[6], model_params[4],
                 model_params[5])
        print(f"wrote {args.ply}")
    if args.stats:
        with open(args.stats, "w") as fh:
            json.dump({"n_before": int(n), "n_after": int(total), "eligible": int(len(eligible)),
                       "replaced": int(len(parents)), "children": int(m), "budget": int(args.budget),
                       "mean_children": float(m / max(len(parents), 1)),
                       "mean_error_replaced": float(mean_e[parents].mean()) if len(parents) else 0.0,
                       "mean_error_eligible": float(mean_e[eligible].mean()) if len(eligible) else 0.0,
                       "unique_owners": int((cnt > 0).sum())}, fh, indent=2)


if __name__ == "__main__":
    main()
