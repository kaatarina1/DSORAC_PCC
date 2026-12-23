"""One-off repair for runs whose pipeline output was not moved into the experiments folder
(run_experiments.py looked for output/<model>_normals_sh<sh>_cr<ratio>.0 while pipeline.py wrote ..._cr<ratio>).

For every run_summary.json without any checkpoints, the matching pipeline output folder is moved into the
run folder and collected again, exactly as run_experiments.run_one does at the end of a run. Runs that are
still in progress have no run_summary.json yet, so they are never touched. Safe to run more than once.

python recover_runs.py              # show what would be done
python recover_runs.py --apply      # do it
"""
import argparse
import json
import shutil
from pathlib import Path

import run_experiments as rx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_root", type=Path, default=Path("D:/Katarina"))
    parser.add_argument("--results_root", type=Path, help="default <work_root>/experiments")
    parser.add_argument("--apply", action="store_true", help="without it only the plan is printed")
    args = parser.parse_args()
    results_root = args.results_root or args.work_root / "experiments"

    for summary_path in sorted(results_root.glob("*/*/run_summary.json")):
        old = json.loads(summary_path.read_text())
        if old["checkpoints"]:
            continue   # already collected
        model, sh, ratio = old["model"], old["sh_degree"], old["target_ratio"]
        run_dir = summary_path.parent
        output = rx.pipeline_output(args.work_root, model, sh, ratio)
        if not output.exists():
            print(f"[missing] {model} sh{sh} cr{ratio}: no {output}, run it again")
            continue

        print(f"[recover] {output} -> {run_dir}")
        if not args.apply:
            continue
        log = (run_dir / "pipeline.log").read_bytes()
        shutil.rmtree(run_dir)   # holds only pipeline.log (kept above) and the empty run_summary.json
        shutil.move(str(output), str(run_dir))
        (run_dir / "pipeline.log").write_bytes(log)
        rx.collect_run(run_dir, model, sh, ratio, rx.las_file(args.work_root, model),
                       old["returncode"], old["wall_seconds"])   # original wall time, not the time of this repair

    if args.apply:
        rx.write_tables(results_root)
        print(f"Tables rebuilt in {results_root}")
    else:
        print("\nDry run, nothing changed. Add --apply to do it.")


if __name__ == "__main__":
    main()
