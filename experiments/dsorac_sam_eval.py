"""DSORAC vs DSORAC + SAM2 layer masks, rendered from the ground truth cameras of every scene.

No Gaussians are involved: the point cloud itself is rendered with DSORAC (capture.js) from every camera in
<pc root>/<scene>_normals_eval/eval.json, at the same resolution and with the same camera model as the 3DGS
evaluation (gaussian_splatting_utils/render_views.py). The DSORAC depth layers are dumped, masked with SAM2
exactly as in the pipeline (gs_pipeline/layer_masks.py, --layer_masks sam) and re-composited. Both versions are
scored with gaussian_splatting_utils/eval_views.py, so the numbers are directly comparable with the 3DGS eval.

eval_views.py weights each pixel by the render's alpha, so an empty pixel costs nothing. Because SAM masks remove
gap-filled pixels, that alone would favour SAM, so two hole-aware numbers are added (metrics.json, "full"):
  psnr_full  PSNR over all valid pixels (GT masks only, no alpha weighting); empty pixels count as black
  coverage   mean render alpha over the valid pixels

Run in the pc_normals env (SAM2 itself runs in the sam2 env, like in the pipeline):
  python experiments/dsorac_sam_eval.py --out D:/Katarina/sam_test/dsorac_gt
  python experiments/dsorac_sam_eval.py --out D:/Katarina/sam_test/dsorac_gt --scenes lego bezigrad
Per scene: <out>/<scene>/{dsorac,dsorac_sam}/<id>_gs.png + metrics_views.json, <id>_panel.png (GT | DSORAC |
DSORAC + SAM), metrics.json. All scenes: <out>/summary.json and a table on stdout.
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "gaussian_splatting_utils"))

from gs_pipeline.dataset import apply_layer_masks   # noqa: E402
from gs_pipeline.evaluation import las_origin       # noqa: E402

SCENES = ["lego", "bezigrad", "celje", "fri", "ljubljanica", "ljubljana_1", "ljubljana_2", "ljubljana_3"]
VARIANTS = ["dsorac", "dsorac_sam"]


def render_size(cfg, cam, gt_dir):
    # Same rule as render_views.py: GT resolution, or evalWidth with the GT aspect
    w, h = Image.open(gt_dir / cam["gt"]).size
    if "evalWidth" in cfg:
        w, h = cfg["evalWidth"], round(h * cfg["evalWidth"] / w)
    return w, h


def to_pose(cam, offset):
    """eval.json camera -> capture.js --poses entry (eye/target are only used for the file name for
    ORTHOGRAPHIC / SPHERICAL; renderImage builds those cameras from the other fields)."""
    projection = cam.get("projection", "PERSPECTIVE")
    pose = {"projection": projection, "radiusRatio": 1.0}
    if projection == "PERSPECTIVE":
        pose.update(eye=list(np.add(cam["eye"], offset)), target=list(np.add(cam["target"], offset)),
                    fovDeg=cam.get("fovDeg", 45))
    elif projection == "ORTHOGRAPHIC":
        eye = np.add([cam.get("panX", 0), cam["eyeY"], cam.get("panZ", 0)], offset)
        pose.update(eye=list(eye), target=list(eye - [0, 1, 0]), eyeY=eye[1], panX=eye[0], panZ=eye[2],
                    zoom=cam["zoom"])
    elif projection == "SPHERICAL":
        eye = np.add(cam["eye"], offset)
        yaw = math.radians(cam.get("yawDeg", 0))
        pose.update(eye=list(eye), target=list(eye + [math.sin(yaw), 0, -math.cos(yaw)]),
                    yawDeg=cam.get("yawDeg", 0), rotationFixDeg=cam.get("rotationFixDeg", [0, 0, 0]))
    else:
        raise ValueError(f"unknown projection {projection}")
    return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in pose.items()}


def render_scene(las, cfg, gt_dir, out):
    """One capture.js run per render size (all cameras of a scene share it in practice)."""
    offset = np.array(cfg["lasOrigin"]) - las_origin(las) if "lasOrigin" in cfg else np.zeros(3)
    groups = {}
    for cam in cfg["cameras"]:
        groups.setdefault(render_size(cfg, cam, gt_dir), []).append(cam)
    names = {}
    for (w, h), cams in groups.items():
        cap = out / f"capture_{w}x{h}"
        shutil.rmtree(cap, ignore_errors=True)
        cap.mkdir(parents=True)
        (cap / "poses.json").write_text(json.dumps([to_pose(c, offset) for c in cams], indent=2))
        subprocess.run(["deno", "task", "capture", str(cap.resolve()), "--type=lookAt",
                        f"--lasFile={Path(las).resolve()}", f"--width={w}", f"--height={h}",
                        f"--poses={(cap / 'poses.json').resolve()}", "--mode=POINTS", "--pointSize=0.2",
                        "--samplingRate=1000000", "--dumpLayers=1"], check=True, cwd=REPO_ROOT)
        # capture.js numbers the files in pose order
        files = sorted(p.name for p in (cap / "images").glob("*.png"))
        assert len(files) == len(cams), f"{len(files)} images for {len(cams)} cameras in {cap}"
        names.update({c["id"]: (cap, f) for c, f in zip(cams, files)})
    return names


def full_metrics(rend_path, cfg, cam, gt_dir):
    from eval_views import load_valid, load_alpha
    rend_img = Image.open(rend_path)
    size = rend_img.size
    gt_img = Image.open(gt_dir / cam["gt"])
    valid = load_valid(gt_img, gt_dir, cfg, cam, size)
    rend = np.asarray(rend_img.convert("RGB"), dtype=np.float32) / 255   # composited over black (composite.wgsl)
    orig = np.asarray(gt_img.convert("RGB").resize(size, Image.LANCZOS), dtype=np.float32) / 255
    mse = ((rend - orig) ** 2).mean(-1)[valid].mean()
    return {"psnr_full": float(10 * np.log10(1 / max(mse, 1e-12))),
            "coverage": float(load_alpha(rend_img)[valid].mean())}


def evaluate_scene(scene, cfg, cfg_path, gt_dir, out, names):
    for v in VARIANTS:
        subprocess.run([sys.executable, str(REPO_ROOT / "gaussian_splatting_utils" / "eval_views.py"),
                        str(out / v), str(cfg_path)], check=True)
    result = {}
    for v in VARIANTS:
        views = json.loads((out / v / "metrics_views.json").read_text())
        full = {c["id"]: full_metrics(out / v / f"{c['id']}_gs.png", cfg, c, gt_dir) for c in cfg["cameras"]}
        mean = dict(views["mean"])
        for k in ("psnr_full", "coverage"):
            mean[k] = float(np.mean([f[k] for f in full.values()]))
        result[v] = {"mean": mean, "views": {i: {**views["views"][i], **full[i]} for i in full}}
    for c in cfg["cameras"]:   # GT | DSORAC | DSORAC + SAM, on black like the metrics see them
        imgs = [Image.open(out / v / f"{c['id']}_gs.png").convert("RGB") for v in VARIANTS]
        gt = Image.open(gt_dir / c["gt"]).convert("RGB").resize(imgs[0].size, Image.LANCZOS)
        Image.fromarray(np.concatenate([np.asarray(i) for i in [gt, *imgs]], 1)).save(out / f"{c['id']}_panel.png")
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


def run_scene(scene, a):
    las = Path(a.pc_root, "pc", f"{scene}_normals.las")
    gt_dir = Path(a.pc_root, f"{scene}_normals_eval")
    cfg_path = gt_dir / "eval.json"
    cfg = json.loads(cfg_path.read_text())
    out = Path(a.out, scene)
    timing = {}

    t = time.perf_counter()
    names = render_scene(las, cfg, gt_dir, out)
    timing["render"] = time.perf_counter() - t

    for v in VARIANTS:
        (out / v).mkdir(exist_ok=True)
    for cam_id, (cap, f) in names.items():
        shutil.copy(cap / "images" / f, out / "dsorac" / f"{cam_id}_gs.png")

    t = time.perf_counter()
    for cap in {cap for cap, _ in names.values()}:
        apply_layer_masks(cap, "sam")          # replaces <cap>/images/* by the masked composites
    timing["sam"] = time.perf_counter() - t
    for cam_id, (cap, f) in names.items():
        shutil.copy(cap / "images" / f, out / "dsorac_sam" / f"{cam_id}_gs.png")

    t = time.perf_counter()
    result = evaluate_scene(scene, cfg, cfg_path, gt_dir, out, names)
    timing["eval"] = time.perf_counter() - t
    result["seconds"] = {k: round(v, 1) for k, v in timing.items()}
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


def print_table(summary):
    keys = ["PSNR", "SSIM", "LPIPS", "psnr_full", "coverage"]
    print(f"\n{'scene':<13}{'variant':<12}" + "".join(f"{k:>11}" for k in keys))
    for scene, res in summary.items():
        if "error" in res:
            print(f"{scene:<13}ERROR {res['error']}")
            continue
        for v in VARIANTS:
            print(f"{scene:<13}{v:<12}" + "".join(f"{res[v]['mean'][k]:>11.4f}" for k in keys))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--scenes", nargs="*", default=SCENES)
    p.add_argument("--pc_root", default="D:/Katarina", help="has pc/<scene>_normals.las and <scene>_normals_eval/")
    a = p.parse_args()

    summary_path = Path(a.out, "summary.json")
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for scene in a.scenes:
        print(f"\n===== {scene}", flush=True)
        try:
            summary[scene] = run_scene(scene, a)
        except Exception as e:   # one broken scene should not stop the others
            print(f"[{scene}] failed: {e!r}", flush=True)
            summary[scene] = {"error": repr(e)}
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2))
    print_table({s: summary[s] for s in a.scenes})


if __name__ == "__main__":
    main()
