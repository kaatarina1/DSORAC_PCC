"""Run pipeline.py for every model x compression ratio x SH degree and collect the results.

python run_experiments.py                         # everything (resumes, finished runs are skipped)
python run_experiments.py --only lego fri         # only these models
python run_experiments.py --collect_only          # just rebuild the CSV tables from finished runs
python run_experiments.py --recollect             # also re-read the run folders first (after reeval_metrics.py)

Ablation (new views x new points x SAM, 8 variants), e.g. bezigrad at cr 16, SH 0, in its own work root:
python run_experiments.py --ablation --work_root D:/Katarina/ablation_cr16 --las_dir D:/Katarina/pc \
       --only bezigrad --ratios 16 --sh_degrees 0 [--repeats 2]
Ablation runs get the tag _v<views>p<points>s<sam>[_rep<k>] in their folder names; normal runs have no tag.
--repeats k additionally runs the full and the all-off variant k more times (run-to-run noise).

SAM version of the main table (normal pipeline + SAM layer masks) on both GPUs. GPU 1 runs one large and one
small run, GPU 0 one small run (all deno captures land on GPU 0 anyway), ljubljana_3 at the end:
python run_experiments.py --sam --gpus 0 1 --slots 1:large 1:small 0:small --last ljubljana_3 \
       --results_root D:/Katarina/experiments/sam --sh_degrees 0 \
       --only bezigrad lego ljubljana_1 ljubljana_2 ljubljana_3 human_1 celje fri ljubljanica
Add --adopt <pid> ... to take over pipeline.py runs of an earlier runner that was stopped (only that python
process killed, its pipeline.py children kept running).

Without --gpus: pairs in PAIRS run at the same time (two pipelines in parallel), the pairs themselves run one
after another, and within one model the runs are sequential, because they share <work_root>/<model>_work.
With --gpus: every run gets its own work copy, all runs go into one queue (longest first) and are spread over
the GPUs; SAM datasets are built first, each once (see run_scheduled).

Every run ends up in its own folder <results_root>/<model>/sh<sh>_cr<ratio>/ with everything pipeline.py
wrote (timings.json, loop_summary.json, eval/iteration_*/metrics_views.json, ...) plus run_summary.json,
which joins those files into one record per checkpoint. From all run summaries two tables are built:
  checkpoints.csv  one row per (run, checkpoint)  -> graphs over the course of training
  runs.csv         one row per run (final model)  -> tables
  timings.csv      one row per run, seconds per pipeline stage
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gs_pipeline.evaluation import compression_ratio, gaussian_count, latest_gaussian_ply

REPO_DIR = Path(__file__).resolve().parent

PAIRS = [
    ("bezigrad", "lego"),
    ("ljubljana_1",),
    ("ljubljana_2",),
    ("fri", "celje", "ljubljanica"),
    ("ljubljana_3",),
    ("lego_sam", "human_1"),
]

# Models that do not follow the <las_dir>/<model>_normals.las + <work_root>/<model>_normals_eval convention.
# pipeline.py names the base dataset <las stem>_sam when SAM is on, so lego_sam uses pc/lego.las (a hard link to
# lego_normals.las) to get the dataset folder <work_root>/lego_sam. "sam": 1 runs every job with --layer_masks sam.
MODEL_SPECS = {
    "lego_sam": {"las": "lego.las", "eval_dir": "lego_normals_eval", "sam": 1},
    # human_1.las is Y-up; human_1_zup.las stores (x, -z, y) so the pipeline's Z-up swap gives the frame of eval.json
    "human_1": {"las": "human_1_zup.las", "eval_dir": "human_1_eval"},
}
COMPRESSION_RATIOS = [2, 8, 16, 32]
SH_DEGREES = [0, 1, 2, 3]

# Ablation variants: new views on/off x new points on/off x SAM layer masks on/off. SAM is the outer loop,
# so all unmasked variants run first. DEFAULT_VARIANT is the normal pipeline (and what all old runs were).
VARIANTS = [{"views": v, "points": p, "sam": s} for s in (0, 1) for v in (1, 0) for p in (1, 0)]
DEFAULT_VARIANT = {"views": 1, "points": 1, "sam": 0}
REPEAT_VARIANTS = [DEFAULT_VARIANT, {"views": 0, "points": 0, "sam": 0}]   # rerun with --repeats

KEY_COLUMNS = ["model", "sh_degree", "target_ratio", "views", "points", "sam", "repeat"]
# PSNR / SSIM / LPIPS: original metric, render-masked (holes in the render are not counted).
# *_gt: masks from the ground truth only (eval.json masks + sceneMask), holes count; see eval_views.py.
METRIC_COLUMNS = ["PSNR", "SSIM", "LPIPS", "PSNR_gt", "SSIM_gt", "LPIPS_gt"]
CHECKPOINT_COLUMNS = KEY_COLUMNS + ["iteration", "loop", "phase", "n_gaussians", "compression_ratio",
                                    "train_psnr", *METRIC_COLUMNS, "elapsed_seconds"]
RUN_COLUMNS = KEY_COLUMNS + ["final_iteration", "n_gaussians", "compression_ratio",
                             *METRIC_COLUMNS, "total_seconds", "stop_reason"]

# Passed to every pipeline run (conda run forwards them to train.py / render scripts). The thread limits keep
# PyTorch's CPU thread pool from taking most of the cores of this shared machine; 18 x 2 parallel runs = 36 cores.
RUN_ENV = {"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "18", "MKL_NUM_THREADS": "18"}

tables_lock = threading.Lock()   # both workers rebuild the same CSV files


# ---------------------------------------------------------------- paths

def las_file(las_dir, model):
    # The dataset marker stores the absolute LAS path, so a moved LAS file means a regenerated dataset
    return Path(las_dir, MODEL_SPECS.get(model, {}).get("las", f"{model}_normals.las"))

def eval_dir(work_root, model):
    return Path(work_root, MODEL_SPECS.get(model, {}).get("eval_dir", f"{model}_normals_eval"))

def pipeline_output(work_root, las, sh, ratio, tag=""):
    # Must match model_path in pipeline.py: <work_root>/output/<las stem>_sh<sh>_cr<int(ratio)><tag>
    return Path(work_root, "output", f"{Path(las).stem}_sh{sh}_cr{int(ratio)}{tag}")

def run_folder(results_root, model, sh, ratio, tag=""):
    return Path(results_root, model, f"sh{sh}_cr{ratio}{tag}")

def run_tag(variant, repeat, args):
    # Normal runs keep their old folder names (no tag), so resuming still finds the finished ones
    if not args.ablation:
        return ""
    return f"_{variant_name(variant)}" + (f"_rep{repeat}" if repeat else "")

def jobs(args):
    """(variant, repeat) pairs that are run for every model x SH degree x ratio."""
    if not args.ablation:
        return [(DEFAULT_VARIANT, 0)]
    variants = [v for v in VARIANTS if not args.variants or variant_name(v) in args.variants]
    return [(v, 0) for v in variants] + [(v, k) for k in range(1, args.repeats + 1) for v in REPEAT_VARIANTS]

def variant_name(variant):
    return f"v{variant['views']}p{variant['points']}s{variant['sam']}"

def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


# ---------------------------------------------------------------- collecting results of one run

def seconds_per_checkpoint(timings):
    # Wall time from the start of the run until each checkpoint was trained. evaluate_gt is left out:
    # it only measures quality for us and is not part of the compression method itself.
    elapsed, at = 0.0, {}
    for stage in timings.get("stages", []):
        if stage["stage"] == "evaluate_gt":
            continue
        elapsed += stage["seconds"]
        if stage["stage"] == "train_initial":
            at[stage["iterations"]] = round(elapsed, 2)
        elif stage["stage"] == "train":
            at[stage["end"]] = round(elapsed, 2)
    return at

def gt_metrics_per_checkpoint(run_dir):
    # Ground truth metrics written by render_eval.evaluate into eval/iteration_<n>/metrics_views.json
    # "mean" -> PSNR/SSIM/LPIPS, "mean_gt_mask" -> PSNR_gt/SSIM_gt/LPIPS_gt (missing in folders not re-evaluated
    # yet with scripts/reeval_metrics.py, those columns then stay empty)
    metrics = {}
    for path in Path(run_dir, "eval").glob("iteration_*/metrics_views.json"):
        iteration = int(path.parent.name.split("_")[1])
        d = json.loads(path.read_text())
        metrics[iteration] = {**d["mean"], **{f"{k}_gt": v for k, v in d.get("mean_gt_mask", {}).items()}}
    return metrics

def collect_run(run_dir, model, sh, ratio, variant, repeat, las, returncode, wall_seconds):
    timings = read_json(run_dir / "timings.json", {})
    loop_summary = read_json(run_dir / "loop_summary.json", {})
    history = {h["checkpoint"]: h for h in loop_summary.get("history", [])}
    gt = gt_metrics_per_checkpoint(run_dir)
    seconds_at = seconds_per_checkpoint(timings)

    # loop_summary only measures r and N at the start of each loop, so the model produced by the
    # last training step is missing there. It is measured here from the last saved point cloud.
    final = None
    if any(Path(run_dir, "point_cloud").glob("iteration_*")):
        final_iteration = int(latest_gaussian_ply(run_dir).parent.name.split("_")[1])
        final = {"iteration": final_iteration,
                 "n_gaussians": gaussian_count(run_dir),
                 "compression_ratio": compression_ratio(las, run_dir, sh)}

    iterations = sorted(set(history) | set(gt) | ({final["iteration"]} if final else set()))
    checkpoints = []
    for it in iterations:
        h = history.get(it, {})
        is_final = final is not None and it == final["iteration"]
        checkpoints.append({
            "iteration": it,
            "loop": h.get("loop"),
            "phase": h.get("phase", "final" if is_final else None),
            "n_gaussians": h.get("N", final["n_gaussians"] if is_final else None),
            "compression_ratio": h.get("r", final["compression_ratio"] if is_final else None),
            "train_psnr": h.get("q"),   # mean PSNR over the training views (pipeline default --error_metric psnr)
            **{m: gt.get(it, {}).get(m) for m in METRIC_COLUMNS},
            "elapsed_seconds": seconds_at.get(it),
        })

    summary = {
        "model": model, "sh_degree": sh, "target_ratio": ratio, **variant, "repeat": repeat,
        "status":"ok" if returncode == 0 else "failed", "returncode": returncode,
        "wall_seconds": round(wall_seconds, 2),
        "stop_reason": loop_summary.get("reason"),
        "final": final,
        "seconds_per_stage": timings.get("totals_per_stage", {}),
        "checkpoints": checkpoints,
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def recollect(results_root, las_dir):
    """Rebuild every run_summary.json from its run folder (e.g. after scripts/reeval_metrics.py added metrics),
    keeping what only the original run knew: return code and wall time."""
    for path in sorted(Path(results_root).glob("*/*/run_summary.json")):
        s = json.loads(path.read_text())
        variant = {k: s.get(k, v) for k, v in DEFAULT_VARIANT.items()}
        returncode = s.get("returncode", 0 if s["status"] == "ok" else 1)
        collect_run(path.parent, s["model"], s["sh_degree"], s["target_ratio"], variant, s.get("repeat", 0),
                    las_file(las_dir, s["model"]), returncode, s["wall_seconds"])


# ---------------------------------------------------------------- tables over all runs

def write_tables(results_root):
    # Rebuilt from all run_summary.json files every time, so a re-run never leaves duplicate rows.
    summaries = [json.loads(p.read_text()) for p in sorted(Path(results_root).glob("*/*/run_summary.json"))]
    summaries = [s for s in summaries if s["status"] == "ok"]

    checkpoint_rows, run_rows, timing_rows, stages = [], [], [], []
    for s in summaries:
        # Summaries written before the ablation have no variant fields: they are all the default variant
        key = {"model": s["model"], "sh_degree": s["sh_degree"], "target_ratio": s["target_ratio"],
               **{k: s.get(k, v) for k, v in DEFAULT_VARIANT.items()}, "repeat": s.get("repeat", 0)}
        checkpoint_rows += [{**key, **c} for c in s["checkpoints"]]
        last = s["checkpoints"][-1] if s["checkpoints"] else {}
        run_rows.append({**key, "final_iteration": last.get("iteration"),
                         "n_gaussians": last.get("n_gaussians"), "compression_ratio": last.get("compression_ratio"),
                         **{m: last.get(m) for m in METRIC_COLUMNS},
                         "total_seconds": s["wall_seconds"], "stop_reason": s["stop_reason"]})
        # Stage columns in the order they first appear (pipeline order); a stage a run skipped stays empty
        per_stage = s.get("seconds_per_stage", {})
        stages += [stage for stage in per_stage if stage not in stages]
        timing_rows.append({**key, **per_stage, "total_seconds": s["wall_seconds"]})

    with tables_lock:
        for name, columns, rows in (("checkpoints.csv", CHECKPOINT_COLUMNS, checkpoint_rows),
                                    ("runs.csv", RUN_COLUMNS, run_rows),
                                    ("timings.csv", KEY_COLUMNS + stages + ["total_seconds"], timing_rows)):
            with open(Path(results_root, name), "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)


# ---------------------------------------------------------------- running

def gpu_env(gpu, threads):
    # Pins a run to one GPU. CUDA numbers GPUs by speed by default; PCI_BUS_ID matches nvidia-smi.
    # The deno WebGPU capture ignores these variables, only the CUDA parts (training, SAM, metrics) follow them.
    env = {**os.environ, **RUN_ENV}
    if gpu is not None:
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
                   OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    return env

def is_done(run_dir):
    previous = read_json(run_dir / "run_summary.json")
    return bool(previous) and previous["status"] == "ok"

def run_one(model, sh, ratio, variant, repeat, args, gpu=None, threads=None):
    tag = run_tag(variant, repeat, args)
    label = f"{model} sh{sh} cr{ratio}{tag}" + (f" [GPU {gpu}]" if gpu is not None else "")
    run_dir = run_folder(args.results_root, model, sh, ratio, tag)
    if is_done(run_dir):
        print(f"[skip] {label}: already done", flush=True)
        return
    if run_dir.exists():   # an earlier failed attempt, kept for debugging
        run_dir.rename(run_dir.with_name(f"{run_dir.name}_failed_{int(time.time())}"))

    las = las_file(args.las_dir, model)
    log_path = Path(args.results_root, "logs", f"{model}_sh{sh}_cr{ratio}{tag}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, "pipeline.py", str(las), "--work_root", str(args.work_root),
           "--sh_degree", str(sh), "--compression_ratio", str(ratio)]
    if tag:
        cmd += ["--tag", tag]
    if not variant["views"]:
        cmd.append("--no_new_views")
    if not variant["points"]:
        cmd.append("--no_new_points")
    if variant["sam"]:
        cmd += ["--layer_masks", "sam"]
    if model in MODEL_SPECS:   # otherwise pipeline.py finds <work_root>/<las stem>_eval itself
        cmd += ["--eval_dir", str(eval_dir(args.work_root, model))]
    data_dir = None
    if args.gpus:
        # Own work copy per run (hard links to the base dataset + this run's captured views), so several runs of
        # one model can run at the same time. Must match base_dir in pipeline.py: <work_root>/<las stem>[_sam]
        base_dir = Path(args.work_root, Path(las).stem + ("_sam" if variant["sam"] else ""))
        data_dir = base_dir.with_name(f"{base_dir.name}_work_sh{sh}_cr{ratio}{tag}")
        cmd += ["--data_dir", str(data_dir)]
    print(f"[start] {label}  (log: {log_path})", flush=True)
    start = time.perf_counter()
    with open(log_path, "w") as log:
        returncode = subprocess.run(cmd, cwd=REPO_DIR, stdout=log, stderr=subprocess.STDOUT,
                                    env=gpu_env(gpu, threads)).returncode
    finish_run(model, sh, ratio, variant, repeat, args, label, log_path, data_dir, returncode,
               time.perf_counter() - start)

def finish_run(model, sh, ratio, variant, repeat, args, label, log_path, data_dir, returncode, wall_seconds):
    """Everything after pipeline.py has exited: remove the work copy, move the output into the run folder, collect.
    Shared by run_one and by adopted runs (--adopt), which were started by an earlier runner."""
    tag = run_tag(variant, repeat, args)
    las = las_file(args.las_dir, model)
    output = pipeline_output(args.work_root, las, sh, ratio, tag)
    run_dir = run_folder(args.results_root, model, sh, ratio, tag)
    if data_dir:   # only links and this run's captures; the base dataset is not touched
        shutil.rmtree(data_dir, ignore_errors=True)

    # pipeline.py always writes to the same folder per (model, sh), so move it away before the next ratio
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        shutil.move(str(output), str(run_dir))
    else:
        run_dir.mkdir()
    shutil.copy(log_path, run_dir / "pipeline.log")

    summary = collect_run(run_dir, model, sh, ratio, variant, repeat, las, returncode, wall_seconds)
    write_tables(args.results_root)
    final = summary["final"] or {}
    print(f"[{summary['status']}] {label}: {wall_seconds / 60:.1f} min, "
          f"r={final.get('compression_ratio', float('nan')):.2f}, N={final.get('n_gaussians')}", flush=True)

def job_variant(model, variant, args):
    # Outside the ablation, SAM is switched on by --sam for all models, or per model by MODEL_SPECS
    if not args.ablation and (args.sam or MODEL_SPECS.get(model, {}).get("sam")):
        return {**variant, "sam": 1}
    return variant

def run_model(model, args):
    for sh in args.sh_degrees:
        for ratio in args.ratios:
            for variant, repeat in jobs(args):
                variant = job_variant(model, variant, args)
                try:
                    run_one(model, sh, ratio, variant, repeat, args)
                except Exception as e:   # one broken run must not stop the remaining ones
                    print(f"[error] {model} sh{sh} cr{ratio}{run_tag(variant, repeat, args)}: {e!r}", flush=True)

def estimate_seconds(model, sh, ratio, args):
    # Only orders the queue: wall time of the same run in --estimate_root (the main table), 1 h if unknown
    previous = read_json(run_folder(args.estimate_root, model, sh, ratio) / "run_summary.json")
    return previous["wall_seconds"] if previous else 3600

def build_sam_dataset(model, gpu, threads, args):
    # scripts/build_sam_dataset.py writes <work_root>/<las stem>_sam, the base_dir pipeline.py uses with SAM.
    # An existing dataset with a matching marker is only checked and reused, which takes seconds.
    las = las_file(args.las_dir, model)
    log_path = Path(args.results_root, "logs", f"{model}_build_sam.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[build] {model} SAM dataset [GPU {gpu}]  (log: {log_path})", flush=True)
    cmd = [sys.executable, "scripts/build_sam_dataset.py", str(las), str(args.work_root)]
    with open(log_path, "w") as log:
        returncode = subprocess.run(cmd, cwd=REPO_DIR, stdout=log, stderr=subprocess.STDOUT,
                                    env=gpu_env(gpu, threads)).returncode
    print(f"[{'ready' if returncode == 0 else 'error'}] {model} SAM dataset", flush=True)
    return returncode == 0

def run_size(model, ratio, args):
    """Rough GPU memory need of a run: point cloud size in MB / compression ratio. The initial model has
    about points / sampling_rate Gaussians and sampling_rate grows with the ratio, so this follows the size of the
    initial model (ljubljana_3 cr2: 1585 MB / 2 = 792 -> 10.7 M Gaussians, ljubljana_1 cr2: 444 -> 6.2 M).
    Wall time is no use here: ljubljana_3 cr32 takes ~2 h with only 0.4 M Gaussians. Higher SH degrees thin more,
    so for them this overestimates, which only makes the scheduler more careful."""
    return las_file(args.las_dir, model).stat().st_size / 2**20 / ratio

def parse_slots(args):
    """[(gpu, kind), ...] from --slots, or every GPU in --gpus --jobs_per_gpu times as a large slot."""
    if not args.slots:
        return [(gpu, "large") for gpu in args.gpus for _ in range(args.jobs_per_gpu)]
    slots = []
    for slot in args.slots:
        gpu, _, kind = slot.partition(":")
        if kind not in ("large", "small"):
            sys.exit(f"--slots {slot}: expected <gpu>:large or <gpu>:small")
        slots.append((int(gpu), kind))
    return slots

def adopt_running(pids, args):
    """Model, SH, ratio, GPU and work copy of pipeline.py processes an earlier runner started (--adopt).
    That runner must already be stopped, otherwise both would collect the same run."""
    import psutil   # only needed for --adopt
    adopted = []
    for pid in pids:
        try:
            proc = psutil.Process(pid)
            cmd, env = proc.cmdline(), proc.environ()
        except psutil.Error as e:
            sys.exit(f"--adopt {pid}: {e!r}")
        if "pipeline.py" not in cmd:
            sys.exit(f"--adopt {pid}: not a pipeline.py process ({' '.join(cmd)[:120]})")
        opt = lambda name: cmd[cmd.index(name) + 1] if name in cmd else None
        if opt("--tag"):
            sys.exit(f"--adopt {pid}: tagged (ablation) runs are not supported")
        las = Path(cmd[cmd.index("pipeline.py") + 1])
        model = next((m for m, spec in MODEL_SPECS.items() if spec["las"] == las.name),
                     las.stem.removesuffix("_normals"))
        adopted.append({"proc": proc, "started": proc.create_time(), "model": model,
                        "sh": int(opt("--sh_degree")), "ratio": int(float(opt("--compression_ratio"))),
                        "variant": {"views": int("--no_new_views" not in cmd),
                                    "points": int("--no_new_points" not in cmd),
                                    "sam": int(opt("--layer_masks") == "sam")},
                        "gpu": int(env.get("CUDA_VISIBLE_DEVICES", "0")), "data_dir": opt("--data_dir")})
    return adopted

def wait_adopted(run, args):
    """Wait until an adopted pipeline.py exits, then finish it exactly like run_one does."""
    import psutil
    model, sh, ratio = run["model"], run["sh"], run["ratio"]
    label = f"{model} sh{sh} cr{ratio} [GPU {run['gpu']}, adopted PID {run['proc'].pid}]"
    print(f"[adopt] {label}: waiting for it to finish", flush=True)
    try:
        returncode = run["proc"].wait()   # on Windows also the exit code of a process that is not our child
    except psutil.Error:
        returncode = None
    if returncode is None:   # exit code unknown: pipeline.py writes "reason" into loop_summary.json only at its end
        summary = read_json(pipeline_output(args.work_root, las_file(args.las_dir, model), sh, ratio)
                            / "loop_summary.json", {})
        returncode = 0 if "reason" in summary else 1
    log_path = Path(args.results_root, "logs", f"{model}_sh{sh}_cr{ratio}.log")   # the old runner's log
    finish_run(model, sh, ratio, run["variant"], 0, args, label, log_path, run["data_dir"], returncode,
               time.time() - run["started"])

def run_scheduled(models, args, adopted=()):
    """Spread all runs over GPU slots, one run per slot at a time.

    Slots come from --slots (e.g. 1:large 1:small 0:small) or, without it, every GPU of --gpus --jobs_per_gpu
    times as a large slot. One worker thread per slot; each takes the next task its slot can start:
      1. checking/building a model's SAM dataset (first, they unblock the runs; models with the most work first),
      2. a run whose dataset is ready. Large slots take the longest run first (by --estimate_root), so no long
         run is left for the end. Small slots take the shortest first and never a large run (run_size above
         --large_mb), so two large models never share a GPU. Models in --last start only when nothing else can.
    The deno capture of every run happens on GPU 0 (WebGPU ignores CUDA_VISIBLE_DEVICES), so GPU 0 should only
    have small slots. Adopted runs (--adopt) keep a slot on their GPU until they finish.
    A failed dataset build drops that model's runs; a failed run does not stop the others.
    """
    slots = parse_slots(args)
    threads = max(1, (os.cpu_count() or len(slots)) // len(slots))   # CPU threads per run, so runs do not oversubscribe
    last = set(args.last or [])
    is_large = lambda task: task[0] == "run" and run_size(task[1], task[3], args) > args.large_mb

    adopted_at = {}   # slot index -> adopted run
    for run in adopted:
        free = [i for i, (gpu, _) in enumerate(slots) if gpu == run["gpu"] and i not in adopted_at]
        if not free:
            sys.exit(f"--adopt: no free slot on GPU {run['gpu']} for {run['model']} cr{run['ratio']}")
        adopted_at[free[0]] = run
    running = {(run["model"], run["sh"], run["ratio"]) for run in adopted}

    runs = []
    for model in models:
        for sh in args.sh_degrees:
            for ratio in args.ratios:
                for variant, repeat in jobs(args):
                    variant = job_variant(model, variant, args)
                    tag = run_tag(variant, repeat, args)
                    if is_done(run_folder(args.results_root, model, sh, ratio, tag)):
                        print(f"[skip] {model} sh{sh} cr{ratio}{tag}: already done")
                        continue
                    if not tag and (model, sh, ratio) in running:
                        continue   # adopted, finished by wait_adopted
                    runs.append((estimate_seconds(model, sh, ratio, args), model, sh, ratio, variant, repeat))
    runs.sort(key=lambda job: (job[1] in last, -job[0]))   # --last models at the end, otherwise longest first
    pending_runs = [("run", *job[1:]) for job in runs]
    large = [t for t in pending_runs if is_large(t)]
    if large and all(kind == "small" for _, kind in slots):
        sys.exit("Large runs but no large slot: " + ", ".join(f"{t[1]} cr{t[3]}" for t in large))
    work = {m: sum(job[0] for job in runs if job[1] == m) for m in models}
    builds = sorted({job[1] for job in runs if job[4]["sam"]}, key=lambda m: -work[m])
    print(f"[plan] {len(runs)} runs + {len(adopted)} adopted, {len(builds)} SAM datasets to check/build, "
          f"slots {[f'{gpu}:{kind}' for gpu, kind in slots]}, {threads} CPU threads per run, "
          f"~{sum(job[0] for job in runs) / 3600 / len(slots):.1f} h if times match {args.estimate_root} "
          f"(SAM runs are usually longer)", flush=True)
    print(f"[plan] large runs (> {args.large_mb} MB per ratio, large slots only): "
          f"{', '.join(f'{t[1]} sh{t[2]} cr{t[3]}' for t in large) or 'none'}", flush=True)
    if last:
        print(f"[plan] at the end: {', '.join(sorted(last))}", flush=True)

    ready = {job[1] for job in runs if not job[4]["sam"]}   # unmasked datasets were checked in check_before_start
    pending = [("build", m) for m in builds] + pending_runs
    cond = threading.Condition()

    def take(kind):
        with cond:
            while True:
                mine = [t for t in pending if kind == "large" or not is_large(t)]
                if not mine:
                    return None   # what is left is for the large slots
                builds_left = [t for t in mine if t[0] == "build"]
                first = [t for t in mine if t[0] == "run" and t[1] not in last]
                then = [t for t in mine if t[0] == "run" and t[1] in last]
                if kind == "small":   # pending is longest first
                    first, then = first[::-1], then[::-1]
                for task in builds_left + first + then:
                    if task[0] == "build" or task[1] in ready or not task[4]["sam"]:
                        pending.remove(task)
                        return task
                cond.wait()   # only runs waiting for a dataset that is being built are left

    def worker(i):
        gpu, kind = slots[i]
        if i in adopted_at:
            try:
                wait_adopted(adopted_at[i], args)
            except Exception as e:
                run = adopted_at[i]
                print(f"[error] adopted {run['model']} sh{run['sh']} cr{run['ratio']}: {e!r}", flush=True)
        while (task := take(kind)) is not None:
            if task[0] == "build":
                try:
                    ok = build_sam_dataset(task[1], gpu, threads, args)
                except Exception as e:
                    print(f"[error] {task[1]} SAM dataset: {e!r}", flush=True)
                    ok = False
                with cond:
                    if ok:
                        ready.add(task[1])
                    else:
                        dropped = [t for t in pending if t[1] == task[1]]
                        pending[:] = [t for t in pending if t[1] != task[1]]
                        print(f"[error] {task[1]}: dataset failed, {len(dropped)} runs dropped", flush=True)
                    cond.notify_all()
                continue
            _, model, sh, ratio, variant, repeat = task
            try:
                run_one(model, sh, ratio, variant, repeat, args, gpu=gpu, threads=threads)
            except Exception as e:   # one broken run must not stop the remaining ones
                print(f"[error] {model} sh{sh} cr{ratio}{run_tag(variant, repeat, args)}: {e!r}", flush=True)

    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        list(pool.map(worker, range(len(slots))))

def check_before_start(models, args, running=()):
    # Fail now rather than hours into the batch. `running` = (model, sh, ratio) of adopted runs, whose output
    # folders exist because they are still being written.
    problems = [f"missing point cloud {las_file(args.las_dir, m)}" for m in models
                if not las_file(args.las_dir, m).exists()]
    outputs = [pipeline_output(args.work_root, las_file(args.las_dir, m), sh, r, run_tag(v, k, args))
               for m in models for sh in args.sh_degrees for r in args.ratios for v, k in jobs(args)
               if run_tag(v, k, args) or (m, sh, r) not in running]
    problems += [f"leftover pipeline output {o} (move or delete it)" for o in outputs if o.exists()]
    if args.gpus:   # parallel runs of one model must not all start building the same unmasked dataset
        problems += [f"missing dataset {Path(args.work_root, las_file(args.las_dir, m).stem)} (run it once without --gpus)"
                     for m in models if any(not job_variant(m, v, args)["sam"] for v, _ in jobs(args))
                     and not Path(args.work_root, las_file(args.las_dir, m).stem, "dataset_params.json").exists()]
    if problems:
        sys.exit("Cannot start:\n  " + "\n  ".join(problems))
    for m in models:
        if not Path(eval_dir(args.work_root, m), "eval.json").exists():
            print(f"[note] {m}: no ground truth eval folder, PSNR/SSIM/LPIPS columns will be empty")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work_root", type=Path, default=Path("D:/Katarina"),
                        help="same as pipeline.py --work_root, holds pc/<model>_normals.las")
    parser.add_argument("--results_root", type=Path, help="default <work_root>/experiments")
    parser.add_argument("--only", nargs="+", help="run only these models (pairs are kept)")
    parser.add_argument("--collect_only", action="store_true", help="only rebuild checkpoints.csv and runs.csv")
    parser.add_argument("--recollect", action="store_true",
                        help="rebuild every run_summary.json from its run folder (after scripts/reeval_metrics.py), "
                             "then the tables; nothing is run")
    parser.add_argument("--ratios", type=int, nargs="+", default=COMPRESSION_RATIOS)
    parser.add_argument("--sh_degrees", type=int, nargs="+", default=SH_DEGREES)
    parser.add_argument("--las_dir", type=Path, help="folder with <model>_normals.las, default <work_root>/pc")
    parser.add_argument("--ablation", action="store_true", help="run all 8 views x points x SAM variants")
    parser.add_argument("--repeats", type=int, default=0,
                        help="with --ablation: run the full and the all-off variant this many extra times")
    parser.add_argument("--variants", nargs="+",
                        help="with --ablation: run only these variants, e.g. v1p1s0 v0p1s0 v0p1s1 (default: all 8)")
    parser.add_argument("--sam", action="store_true",
                        help="normal pipeline with SAM layer masks for every model (use its own --results_root)")
    parser.add_argument("--gpus", type=int, nargs="+",
                        help="spread all runs over these GPUs (nvidia-smi numbers) instead of PAIRS, see run_scheduled")
    parser.add_argument("--jobs_per_gpu", type=int, default=2, help="with --gpus: runs at the same time per GPU")
    parser.add_argument("--slots", nargs="+",
                        help="with --gpus, replaces --jobs_per_gpu: one run slot each, <gpu>:large (longest run "
                             "first) or <gpu>:small (shortest first, never a large run), e.g. 1:large 1:small 0:small")
    parser.add_argument("--large_mb", type=float, default=300,
                        help="with --slots: a run is large if its point cloud (MB) / ratio is above this "
                             "(300: ljubljana_1/2/3 at cr2)")
    parser.add_argument("--last", nargs="+", help="with --gpus: start the runs of these models only at the end")
    parser.add_argument("--adopt", type=int, nargs="+",
                        help="with --gpus: PIDs of pipeline.py runs an earlier, already stopped runner started; "
                             "each keeps a slot on its GPU and is collected when it finishes")
    parser.add_argument("--estimate_root", type=Path,
                        help="with --gpus: finished runs whose wall times order the queue, default <work_root>/experiments")
    args = parser.parse_args()
    args.las_dir = args.las_dir or args.work_root / "pc"
    args.results_root = args.results_root or args.work_root / "experiments"
    args.estimate_root = args.estimate_root or args.work_root / "experiments"
    if args.sam and args.ablation:
        sys.exit("--sam is for normal runs; the ablation already runs every variant with and without SAM")
    if args.variants:
        unknown = set(args.variants) - {variant_name(v) for v in VARIANTS}
        if unknown or not args.ablation:
            sys.exit(f"--variants needs --ablation and names like v1p1s0 (unknown: {sorted(unknown)})")
    args.results_root.mkdir(parents=True, exist_ok=True)

    if args.recollect:
        recollect(args.results_root, args.las_dir)
    if args.collect_only or args.recollect:
        write_tables(args.results_root)
        return

    pairs = [tuple(m for m in pair if not args.only or m in args.only) for pair in PAIRS]
    pairs = [pair for pair in pairs if pair]
    if (args.slots or args.last or args.adopt) and not args.gpus:
        sys.exit("--slots, --last and --adopt only work together with --gpus")
    adopted = adopt_running(args.adopt, args) if args.adopt else []
    check_before_start([m for pair in pairs for m in pair], args, {(r["model"], r["sh"], r["ratio"]) for r in adopted})

    if args.gpus:
        run_scheduled([m for pair in pairs for m in pair], args, adopted)
        write_tables(args.results_root)
        print(f"\nDone. Tables in {args.results_root}")
        return

    for pair in pairs:
        print(f"\n===== {' + '.join(pair)}", flush=True)
        with ThreadPoolExecutor(max_workers=len(pair)) as pool:
            list(pool.map(lambda model: run_model(model, args), pair))

    write_tables(args.results_root)
    print(f"\nDone. Tables in {args.results_root}")


if __name__ == "__main__":
    main()
