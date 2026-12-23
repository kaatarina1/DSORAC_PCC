"""Recompute metrics_views.json of finished runs with the current eval_views.py (adds the gt_mask and full
metrics next to the original render-masked one, which is kept as stored: it does not depend on the masks).
Uses the stored renders <id>_gs.png, so nothing is rendered again.

Finds every <root>/**/experiments/<model>/<run>/eval/iteration_*/metrics_views.json (and also
<root>/<model>/<run>/eval/... when root is an experiments folder itself); the ground truth is
<work_root>/<model>_normals_eval/eval.json (or MODEL_SPECS in run_experiments.py).

python scripts/reeval_metrics.py D:/Katarina/ablation_nokeep            # all ablation runs
python scripts/reeval_metrics.py D:/Katarina/experiments --exclude D:/Katarina/experiments/sam
python scripts/reeval_metrics.py D:/Katarina/experiments --skip_done    # only folders without the new metrics
"""
import argparse
import json
import sys
import time
from pathlib import Path

import lpips
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "gaussian_splatting_utils"))
import run_experiments as rx
from eval_views import evaluate_dir


def model_of(metrics_path):
    # .../<model>/<run>/eval/iteration_<n>/metrics_views.json, or a pipeline output folder that was never moved
    # (e.g. the one-shot runs): .../output/<las stem>_sh<sh>_cr<ratio><tag>/eval/...
    run, parent = metrics_path.parents[2].name, metrics_path.parents[3].name
    if parent == "output":
        return run.split("_normals")[0] if "_normals" in run else run.split("_sh")[0]
    return parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--work_root", type=Path, default=Path("D:/Katarina"), help="where <model>_normals_eval is")
    p.add_argument("--skip_done", action="store_true", help="skip folders that already have mean_gt_mask")
    p.add_argument("--recompute_original", action="store_true",
                   help="also recompute the original render-masked metric and its images (unchanged, slower)")
    p.add_argument("--exclude", nargs="+", type=Path, default=[],
                   help="folders to leave out, e.g. D:/Katarina/experiments/sam while that batch is still running")
    a = p.parse_args()

    excluded = [e.resolve() for e in a.exclude]
    paths = sorted({m for root in a.roots for m in root.rglob("eval/iteration_*/metrics_views.json")
                    if not any(m.resolve().is_relative_to(e) for e in excluded)})
    print(f"{len(paths)} eval folders", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lp = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device)
    t0, done, failed = time.perf_counter(), 0, []
    for i, path in enumerate(paths, 1):
        if a.skip_done and "mean_gt_mask" in json.loads(path.read_text()):
            continue
        config = rx.eval_dir(a.work_root, model_of(path)) / "eval.json"
        try:
            evaluate_dir(path.parent, config, lp, device, verbose=False, keep_original=not a.recompute_original)
            done += 1
        except Exception as e:   # e.g. a run without renders; keep going
            failed.append(path)
            print(f"[error] {path}: {e!r}", flush=True)
        if i % 10 == 0 or i == len(paths):
            print(f"{i}/{len(paths)}  {time.perf_counter() - t0:.0f}s", flush=True)
    print(f"Done: {done} recomputed, {len(failed)} failed")


if __name__ == "__main__":
    main()
