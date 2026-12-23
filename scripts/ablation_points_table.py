"""Ablation with new points fixed on: views on/off x SAM on/off, per scene and compression ratio.

Collects the variants v1p1s0, v0p1s0, v1p1s1, v0p1s1 from
  - D:/Katarina/ablation_nokeep/<scene>_cr<r>/experiments/runs.csv   (bezigrad, lego, ljubljana_1: all 8 variants)
  - D:/Katarina/ablation_points/runs.csv                             (celje, ljubljana_3, human_1: v1p1s0 v0p1s0 v0p1s1)
  - D:/Katarina/experiments/sam/runs.csv                             (v1p1s1 of the new scenes = the normal SAM runs,
                                                                     same code and stopping rule as the ablation)
and prints one Markdown table per scene (r = reached compression ratio, *_gt metrics) plus the effect of the
new views with and without SAM.

python scripts/ablation_points_table.py
"""
import csv
from pathlib import Path

ROOT = Path("D:/Katarina")
SCENES = ["bezigrad", "lego", "ljubljana_1", "celje", "ljubljana_3", "human_1"]
RATIOS = ["8", "32"]
VARIANTS = [("1", "0"), ("0", "0"), ("1", "1"), ("0", "1")]   # (views, sam), points always 1
METRICS = [("PSNR_gt", 1, "{:.2f}"), ("SSIM_gt", 1, "{:.4f}"), ("LPIPS_gt", -1, "{:.4f}")]


def read(path):
    return list(csv.DictReader(open(path))) if Path(path).exists() else []


def collect():
    runs = {}
    for path in sorted(ROOT.glob("ablation_nokeep/*/experiments/runs.csv")) + [ROOT / "ablation_points/runs.csv"]:
        for r in read(path):
            if r["repeat"] == "0" and r["points"] == "1":
                runs[(r["model"], r["target_ratio"], r["views"], r["sam"])] = r
    for r in read(ROOT / "experiments/sam/runs.csv"):   # v1p1s1 of the scenes that are not in ablation_nokeep
        key = (r["model"], r["target_ratio"], "1", "1")
        if r["sh_degree"] == "0" and r["repeat"] == "0" and key not in runs:
            runs[key] = r
    return runs


def main():
    runs = collect()
    for scene in SCENES:
        rows = {(cr, v, s): runs.get((scene, cr, v, s)) for cr in RATIOS for v, s in VARIANTS}
        print(f"\n### {scene}")
        print("| views | SAM | " + " | ".join(f"cr{cr} r | PSNR_gt | SSIM_gt | LPIPS_gt" for cr in RATIOS) + " |")
        print("|---|---|" + "---|" * 4 * len(RATIOS))
        best = {}
        for cr in RATIOS:
            done = [(v, s) for v, s in VARIANTS if rows[(cr, v, s)] and rows[(cr, v, s)]["PSNR_gt"]]
            for m, sign, _ in METRICS:
                if done:
                    best[(cr, m)] = max(done, key=lambda k: sign * float(rows[(cr,) + k][m]))
        for v, s in VARIANTS:
            cells = []
            for cr in RATIOS:
                r = rows[(cr, v, s)]
                if not r or not r["PSNR_gt"]:
                    cells += ["missing"] + ["-"] * len(METRICS)
                    continue
                cells.append(f"{float(r['compression_ratio']):.1f}" if r["compression_ratio"] else "-")
                for m, _, fmt in METRICS:
                    x = fmt.format(float(r[m]))
                    cells.append(f"**{x}**" if best.get((cr, m)) == (v, s) else x)
            print(f"| {'on' if v == '1' else 'off'} | {'on' if s == '1' else 'off'} | " + " | ".join(cells) + " |")
        effects = []
        for cr in RATIOS:
            for s in ("0", "1"):
                on, off = rows[(cr, "1", s)], rows[(cr, "0", s)]
                if on and off and on["PSNR_gt"] and off["PSNR_gt"]:
                    d = [float(on[m]) - float(off[m]) for m, _, _ in METRICS]
                    effects.append(f"cr{cr} {'SAM' if s == '1' else 'no SAM'}: "
                                   f"{d[0]:+.2f} dB / {d[1]:+.4f} / {d[2]:+.4f}")
        if effects:
            print("\nNew views on - off (PSNR_gt / SSIM_gt / LPIPS_gt): " + "; ".join(effects))


if __name__ == "__main__":
    main()
