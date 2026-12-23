"""Merge the LOD trees of subtiles (lod_pipeline.py per subtile) into one tree of the whole tile.

Every subtile was trained in its own frame (read_point_cloud / LasLoader centre each LAS on itself), with a
buffer around its core. A subtile tree is moved to the tile frame by a translation (rotations, scales and SH are
unchanged by it) and cropped by whole subtrees: a Gaussian is kept when the level 0 Gaussian it descends from
(its root) lies in the core. Cropping by root keeps every tree consistent (no orphans, no parent without its
children) and gives every level the same seam, the boundary between roots of neighbouring subtiles. All
subtiles must share the level radii (lod_pipeline.py --h / --final_radius), the blend uses one schedule.

python lod_merge.py --spec merge.json --out_state merged/lod_state.pth [--ply merged/point_cloud.ply]
  merge.json: [{"state": ".../lod_state.pth", "offset": [dx, dy, dz], "core": [x0, x1, z0, z1]}, ...]
  offset and core in the tile frame (core in x and z, the ground plane; +-inf for open sides).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import lod_tree as lt


def roots(s):
    r = torch.arange(s["xyz"].shape[0], device=s["xyz"].device)
    for _ in range(int(s["level"].max())):
        has = s["parent"][r] >= 0
        r[has] = s["parent"][r[has]]
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True)
    p.add_argument("--out_state", required=True)
    p.add_argument("--ply")
    a = p.parse_args()
    spec = json.loads(Path(a.spec).read_text())

    parts, radii, base = [], None, 0
    for e in spec:
        s = lt.load_state(e["state"])
        if radii is None:
            radii, focal, sh = s["radii"], s["focal_ref"], s["sh_degree"]
        assert len(s["radii"]) == len(radii) and np.allclose(s["radii"], radii, rtol=1e-4), \
            f"{e['state']}: radii {s['radii']} differ from {radii}, run the subtiles with the same --h / --final_radius"
        assert s["sh_degree"] == sh
        s["xyz"] = s["xyz"] + torch.tensor(e["offset"], dtype=torch.float32, device="cuda")
        x0, x1, z0, z1 = e["core"]
        rx = s["xyz"][roots(s)]
        keep = (rx[:, 0] >= x0) & (rx[:, 0] < x1) & (rx[:, 2] >= z0) & (rx[:, 2] < z1)
        new_index = torch.cumsum(keep.long(), 0) - 1
        part = {k: s[k][keep] for k in lt.PARAMS + ("level", "child_level")}
        par = s["parent"][keep]
        part["parent"] = torch.where(par >= 0, new_index[par.clamp_min(0)] + base, par)
        part["spatial_lr_scale"] = s["spatial_lr_scale"]
        parts.append(part)
        base += int(keep.sum())
        print(f"{e['state']}: kept {int(keep.sum())} / {len(keep)}")

    merged = lt.new_state(*(torch.cat([q[k] for q in parts]) for k in lt.PARAMS), sh_degree=sh,
                          spatial_lr_scale=float(np.mean([q["spatial_lr_scale"] for q in parts])),
                          radii=radii, focal_ref=focal)
    for k in ("level", "parent", "child_level"):
        merged[k] = torch.cat([q[k] for q in parts])
    # consistency: parents point to Gaussians one or more levels up that list the child's level
    has = merged["parent"] >= 0
    assert torch.equal(merged["child_level"][merged["parent"][has]], merged["level"][has])
    lt.save_state(merged, a.out_state)
    if a.ply:
        lt.export_ply(merged, a.ply)
    info = lt.summary(merged)
    lt.write_json(Path(a.out_state).with_suffix(".json"), info)
    print(info)


if __name__ == "__main__":
    main()
