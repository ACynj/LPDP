#!/usr/bin/env python3
"""Learning-rate selection of the completion models (robustness experiments, script 17_variant_pipeline.py).

The learning rate of every completion model was chosen from {0.01, 0.1} by the validation MRR printed by
05_kgc.py: the mean reciprocal rank on the validation queries (at most 400), evaluated every five epochs during
training. The logs of all trained combinations are in results/tables/lr_selection/logs/ and in
results/tables/<variant>/logs/05_kgc.txt (the variants that were planned with).

  DistMult 0.01   main model of the paper (pre-specified learning rate), 8:1:1 split
  DistMult 0.1    robustness variant, 8:1:1 split
  TransE   0.01 / 0.1, ComplEx 0.01 / 0.1   8:1:1 split
  DistMult 0.01   low-resource split (5:2.5:2.5), results/tables/lr50

A learning rate is selected per model by the mean validation MRR over the nine graphs (the main experiments keep the
pre-specified rate 0.01 of DistMult). The top-1 hit rate is that on the validation and test queries.

Writes results/tables/lr_selection.csv
Usage: python3 18_lr_selection.py
"""
import csv
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAB = Path(os.environ.get("LPDP_TABLES") or ROOT / "results" / "tables")
LOGS = ROOT / "results" / "tables" / "lr_selection" / "logs"
ORDER = ["edu_dm", "edu_geo", "edu_phy", "edu_pre", "edu_course", "edu_course_tc", "onet_job", "onet_job35",
         "esco_job"]
RUNS = [  # (log file, model, learning rate, split)
    ("05_kgc_distmult_0.01_main_split.txt", "distmult", 0.01, "8:1:1"),
    ("05_kgc_distmult_0.01_low_resource.txt", "distmult", 0.01, "5:2.5:2.5"),
    ("05_kgc_transe_0.1.txt", "transe", 0.1, "8:1:1"),
    ("05_kgc_complex_0.01.txt", "complex", 0.01, "8:1:1"),
    ("05_kgc_distmult_0.1.txt", "distmult", 0.1, "8:1:1"),
    ("05_kgc_transe_0.01.txt", "transe", 0.01, "8:1:1"),
    ("05_kgc_complex_0.1.txt", "complex", 0.1, "8:1:1"),
]


def parse(path):
    """{graph: (best validation MRR, top-1 hit rate)} from one 05_kgc.py log."""
    mrr, top1 = {}, {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\[(\w+)\] best valid MRR=([\d.]+)", line)
        if m:
            mrr[m.group(1)] = float(m.group(2))
        m = re.match(r"\[(\w+)\] top-1 hit rate \(valid\+test\) = ([\d.]+)", line)
        if m:
            top1[m.group(1)] = float(m.group(2))
    return {g: (mrr[g], top1[g]) for g in ORDER if g in mrr and g in top1}


def main():
    rows = []
    for fname, model, lr, split in RUNS:
        p = LOGS / fname
        if not p.exists():      # the planned variants: the pipeline keeps the log with its result tables
            variant = {("distmult", 0.1): "distmult_lr01", ("transe", 0.01): "transe", ("complex", 0.1): "complex"}
            p = TAB / variant[(model, lr)] / "logs" / "05_kgc.txt"
        res = parse(p)
        assert len(res) == len(ORDER), (p, sorted(res))
        rows.append({"model": model, "lr": lr, "split": split, "graph": "mean over graphs",
                     "valid_mrr": round(sum(v[0] for v in res.values()) / len(res), 4),
                     "top1_hit_rate": round(sum(v[1] for v in res.values()) / len(res), 4)})
        for g in ORDER:
            rows.append({"model": model, "lr": lr, "split": split, "graph": g, "valid_mrr": res[g][0],
                         "top1_hit_rate": res[g][1]})
        print(f"{model:9s} lr={lr:<5} {split:11s} mean valid MRR={rows[-10]['valid_mrr']:.4f} "
              f"mean top-1={rows[-10]['top1_hit_rate']:.4f}")
    with open(TAB / "lr_selection.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"written {TAB / 'lr_selection.csv'}")


if __name__ == "__main__":
    main()
