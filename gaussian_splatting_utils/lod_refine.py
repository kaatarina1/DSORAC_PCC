"""Create a LOD state from a 3DGS checkpoint, or add the next level to it.

Init (level 0 = the trained coarse model):
  python lod_refine.py --init_checkpoint <model>/chkpnt10000.pth --radius <D0> --focal_ref <px> --out_state s0.pth

Refine (level k -> k+1). Candidates are the Gaussians of cut(k). Each point of the pool (the point sample of
level k+1) and each extra point is given to the candidate that contributes most to it (opacity * exp(-d^2 / 2),
d = Mahalanobis distance, among the nearest centres). Candidates with the highest mean point error (error of
cut(k) in the level k+1 cameras, projected to the pool points) are refined: every pool point they own becomes
one of their children, so the children cover the whole parent and nothing is left uncovered when it fades out.
Extra points (error-driven points from the full cloud, the improvement round) always become children of their
owner, and an owner that was not refined yet is refined with its pool points as well.
  python lod_refine.py --state s0.pth --out_state s1.pth --parent_cut 0 --new_level 1 --radius <D1> \
      --points points.npy --colors colors.npy --pool pool1.npy --error error1.npy --refine_frac 0.5
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaussian-splatting"))
from utils.general_utils import build_rotation

import lod_tree as lt


@torch.no_grad()
def assign_owner(s, cand, P, k=16, chunk=1 << 18):
    """For each point the candidate Gaussian (index into the state) that contributes most at that point."""
    X = s["xyz"][cand]
    k = min(k, len(cand))
    _, nn_idx = cKDTree(X.cpu().numpy()).query(P, k=k, workers=-1)
    nn_idx = nn_idx.reshape(len(P), k)
    inv_s = 1.0 / torch.exp(s["scaling"][cand]).clamp_min(1e-9)
    R = build_rotation(s["rotation"][cand])                   # (N, 3, 3), world = R @ local
    log_a = torch.log(torch.sigmoid(s["opacity"][cand]).squeeze(1).clamp_min(1e-6))
    owner = np.empty(len(P), dtype=np.int64)
    for a in range(0, len(P), chunk):
        nn = torch.from_numpy(nn_idx[a:a + chunk]).cuda()
        p = torch.from_numpy(np.ascontiguousarray(P[a:a + chunk], dtype=np.float32)).cuda()
        diff = p[:, None, :] - X[nn]                                  # (m, k, 3)
        local = torch.einsum("mkji,mkj->mki", R[nn], diff) * inv_s[nn]
        score = log_a[nn] - 0.5 * (local ** 2).sum(-1)
        best = nn.gather(1, score.argmax(1, keepdim=True)).squeeze(1)
        owner[a:a + chunk] = cand[best.cpu().numpy()]
    return owner


def child_scales(xyz_children, xyz_pool, max_scale):
    tree = cKDTree(xyz_pool)
    kq = min(4, len(xyz_pool))
    d, _ = tree.query(xyz_children, k=kq, workers=-1)
    d = d.reshape(len(xyz_children), kq)
    dist2 = (d[:, 1:] ** 2).mean(1) if kq > 1 else np.full(len(xyz_children), 1e-4)
    return np.clip(np.sqrt(np.clip(dist2, 1e-14, None)), 1e-7, max_scale)


def refine(s, args):
    pts = np.load(args.points, mmap_mode="r")
    cols = np.load(args.colors, mmap_mode="r")
    cand_mask = lt.cut_mask(s, args.parent_cut)
    cand = cand_mask.nonzero(as_tuple=True)[0].cpu().numpy()
    child_level = s["child_level"].cpu().numpy()
    n = s["xyz"].shape[0]
    print(f"{n} Gaussians, {len(cand)} candidates in cut({args.parent_cut})")

    pool = np.load(args.pool)
    P_pool = np.asarray(pts[pool], dtype=np.float32)
    own_pool = assign_owner(s, cand, P_pool)

    refine_set = np.zeros(n, dtype=bool)
    if args.error:
        E = np.load(args.error)
        seen = np.isfinite(E) & (E >= 0)
        cnt = np.bincount(own_pool[seen], minlength=n)
        mean_e = np.bincount(own_pool[seen], weights=E[seen], minlength=n) / np.maximum(cnt, 1)
        n_pool = np.bincount(own_pool, minlength=n)
        eligible = np.zeros(n, dtype=bool)
        eligible[cand] = True
        eligible &= (child_level < 0) & (cnt > 0) & (n_pool >= 2)
        el = np.where(eligible)[0]
        n_ref = int(round(args.refine_frac * len(el)))
        chosen = el[np.argsort(-mean_e[el])[:n_ref]]
        refine_set[chosen] = True
        print(f"{len(el)} eligible, refining {n_ref} with the highest mean error "
              f"(mean error chosen {mean_e[chosen].mean() if n_ref else 0:.4g}, all {mean_e[el].mean() if len(el) else 0:.4g})")

    extra_idx = np.zeros(0, dtype=np.int64)
    own_extra = np.zeros(0, dtype=np.int64)
    if args.extra:
        extra_idx = np.load(args.extra).astype(np.int64)
        if len(extra_idx):
            own_extra = assign_owner(s, cand, np.asarray(pts[extra_idx], dtype=np.float32))
            newly = np.unique(own_extra[child_level[own_extra] < 0])
            refine_set[newly] = True
            print(f"{len(extra_idx)} extra points, {len(newly)} more candidates refined for them")

    take_pool = refine_set[own_pool] & (child_level[own_pool] < 0)   # coverage of the newly refined ones
    child_pts = np.concatenate([pool[take_pool], extra_idx])
    child_par = np.concatenate([own_pool[take_pool], own_extra])
    if len(child_pts) == 0:
        print("nothing to refine")
        return s

    xyz = np.asarray(pts[child_pts], dtype=np.float32)
    rgb = np.asarray(cols[child_pts], dtype=np.float32)
    max_scale = torch.exp(s["scaling"]).max(1).values.cpu().numpy()[child_par]
    scales = child_scales(xyz, P_pool, max_scale)
    s = lt.append_children(s, child_par, xyz, rgb, scales, args.new_level, args.init_opacity)
    print(f"added {len(child_pts)} children on level {args.new_level} "
          f"to {len(np.unique(child_par))} parents, total {s['xyz'].shape[0]}")
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init_checkpoint", help="3DGS checkpoint that becomes level 0")
    p.add_argument("--focal_ref", type=float, help="focal length (px) of the training cameras, with --init_checkpoint")
    p.add_argument("--state")
    p.add_argument("--out_state", required=True)
    p.add_argument("--radius", type=float, required=True, help="camera distance of the new level")
    p.add_argument("--parent_cut", type=int)
    p.add_argument("--new_level", type=int)
    p.add_argument("--points")
    p.add_argument("--colors")
    p.add_argument("--pool", help="indices into points.npy, the point sample of the new level")
    p.add_argument("--error", help="per pool point error (negative or nan = not seen)")
    p.add_argument("--refine_frac", type=float, default=0.5)
    p.add_argument("--extra", help="indices into points.npy that always become children")
    p.add_argument("--init_opacity", type=float, default=0.1)
    p.add_argument("--summary", help="write a json summary of the tree")
    args = p.parse_args()

    if args.init_checkpoint:
        s = lt.state_from_checkpoint(args.init_checkpoint, [args.radius], args.focal_ref)
    else:
        s = lt.load_state(args.state)
        radii = s["radii"]
        while len(radii) <= args.new_level:
            radii.append(args.radius)
        radii[args.new_level] = args.radius
        s = refine(s, args)
    lt.save_state(s, args.out_state)
    info = lt.summary(s)
    print(info)
    if args.summary:
        lt.write_json(args.summary, info)


if __name__ == "__main__":
    main()
