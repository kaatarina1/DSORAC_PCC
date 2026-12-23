"""Prepare an aerial LiDAR tile (e.g. ARSO GKOT .laz) for the pipeline: LAZ -> LAS without the noise classes,
shifted to a local origin, plus square subtiles with an overlap buffer for tile_lod_pipeline.py.

No normals are computed: the DSORAC renderer (POINTS mode, the default of capture.js) and the LOD pipeline do
not need them (scripts/calculate_normals.py is only needed for the disk / 2D Gaussian renderers).

The coordinates are shifted by the tile origin (lower left corner of the subtile grid, rounded to a metre), because
js/LasLoader.js keeps positions as float32 before centring them, which at Slovenian D96/TM coordinates
(x ~ 400 000 m) rounds them to 3 cm. The shift is stored in tiles.json, add it back to georeference results.

python scripts/prepare_tile.py D:/Katarina/GKOT_394_88.laz --out D:/Katarina/GKOT_394_88_tiles
  -> <out>/GKOT_394_88.las                 the whole tile
     <out>/subtiles/GKOT_394_88_x<i>_y<j>.las   core size x size m + buffer on every side
     <out>/tiles.json                      origin, grid and the core of every subtile (shifted LAS coordinates)
"""
import argparse
import json
from pathlib import Path

import laspy
import numpy as np

NOISE = (7, 18)   # ASPRS low point (noise) and high noise


def write_las(path, src, mask, origin):
    header = laspy.LasHeader(point_format=src.header.point_format, version=src.header.version)
    header.offsets = np.zeros(3)
    header.scales = np.full(3, 0.001)
    out = laspy.LasData(header)
    out.points = laspy.ScaleAwarePointRecord.zeros(int(mask.sum()), header=header)
    for name in src.point_format.dimension_names:
        if name not in ("X", "Y", "Z"):
            out[name] = np.asarray(src[name])[mask]
    out.x = np.asarray(src.x)[mask] - origin[0]
    out.y = np.asarray(src.y)[mask] - origin[1]
    out.z = np.asarray(src.z)[mask]
    out.write(str(path))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("laz")
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=float, default=125.0, help="subtile core size (m)")
    p.add_argument("--buffer", type=float, default=12.5, help="overlap added on every side of a subtile (m)")
    p.add_argument("--drop_classes", type=int, nargs="*", default=list(NOISE))
    a = p.parse_args()

    name = Path(a.laz).stem
    out = Path(a.out)
    (out / "subtiles").mkdir(parents=True, exist_ok=True)

    las = laspy.read(a.laz)
    cls = np.asarray(las.classification)
    keep = ~np.isin(cls, a.drop_classes)
    print(f"{las.header.point_count} points, dropping {int((~keep).sum())} of classes {a.drop_classes}")
    X, Y = np.asarray(las.x), np.asarray(las.y)

    origin = np.floor([X[keep].min(), Y[keep].min()] + np.array([0.5, 0.5]))   # nearest metre
    nx = max(1, int(round((X[keep].max() - origin[0]) / a.size)))
    ny = max(1, int(round((Y[keep].max() - origin[1]) / a.size)))
    print(f"origin {origin.tolist()}, grid {nx} x {ny} subtiles of {a.size} m + {a.buffer} m buffer")

    write_las(out / f"{name}.las", las, keep, origin)
    x, y = X - origin[0], Y - origin[1]
    subtiles = []
    for i in range(nx):
        for j in range(ny):
            # the outer cores extend to everything beyond the grid, so every point has exactly one core
            core = [i * a.size if i > 0 else -np.inf, (i + 1) * a.size if i < nx - 1 else np.inf,
                    j * a.size if j > 0 else -np.inf, (j + 1) * a.size if j < ny - 1 else np.inf]
            box = [i * a.size - a.buffer, (i + 1) * a.size + a.buffer, j * a.size - a.buffer, (j + 1) * a.size + a.buffer]
            m = keep & (x >= box[0]) & (x < box[1]) & (y >= box[2]) & (y < box[3])
            in_core = keep & (x >= core[0]) & (x < core[1]) & (y >= core[2]) & (y < core[3])
            sub = f"{name}_x{i}_y{j}"
            write_las(out / "subtiles" / f"{sub}.las", las, m, origin)
            subtiles.append({"name": sub, "i": i, "j": j, "core": [float(c) for c in core],
                             "n_points": int(m.sum()), "n_core": int(in_core.sum())})
            print(f"{sub}: {int(m.sum())} points ({int(in_core.sum())} in the core)")

    info = {"source": str(Path(a.laz).resolve()), "name": name, "las": str((out / f"{name}.las").resolve()),
            "origin": origin.tolist(), "size": a.size, "buffer": a.buffer, "grid": [nx, ny],
            "dropped_classes": a.drop_classes, "subtiles": subtiles,
            "note": "x, y in the LAS files = D96/TM easting, northing - origin; z unchanged; core = [x0, x1, y0, y1]"}
    (out / "tiles.json").write_text(json.dumps(info, indent=2))
    print(f"-> {out / 'tiles.json'}")


if __name__ == "__main__":
    main()
