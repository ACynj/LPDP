#!/usr/bin/env python3
"""Robustness variants of the main experiment: a low-resource split and other completion models.

  lr50     train/valid/test = 50/25/25 (04_build_all.py --train-frac 0.5 --valid-frac 0.25, written to
           data/processed_lr50); DistMult is retrained on the smaller training set
  transe          TransE instead of DistMult on the standard split (data/processed/preds_transe)
  complex         ComplEx instead of DistMult on the standard split (data/processed/preds_complex)
  distmult_lr01   DistMult with learning rate 0.1 instead of 0.01 (data/processed/preds_distmult_lr01)
  top10 / top20    larger candidate pools: the main experiment's DistMult keeps the top-10 / top-20 candidates of
                   every query instead of the top-5 (data/processed/preds_top10, data/processed/preds_top20)
  strict           leakage-controlled holdout (04_build_all.py --strict, written to data/processed_strict):
                   validation and test triples that the training graph implies (reversed edge or two-hop path of the
                   same relation) are moved to the training set; DistMult is retrained on it
For the completion models, the learning rate was chosen from {0.01, 0.1} by the validation MRR: 0.01 for TransE and
0.1 for DistMult and ComplEx (the main experiments use DistMult with 0.01).

Each variant runs the main comparison (07_experiments.py main), failure recovery (recovery), the 100-seed random
selection experiment with the calibration table and the expected-versus-realized analysis
(11_submission_supplement.py) and the instance-level selection analysis (13_selection_gain.py); the result tables
are written to results/tables/<variant>/. The directories are passed through the environment variables LPDP_PROC,
LPDP_PREDS and LPDP_TABLES (see lpdp.py). The completion model keeps the training protocol of the main experiment.
Usage: python3 17_variant_pipeline.py lr50|transe|complex|distmult_lr01|top10|top20|strict [--skip-train]
"""
import os
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
PROC = ROOT / "data/processed"
TABLES = ROOT / "results/tables"

VARIANTS = {
    "lr50": {"proc": ROOT / "data/processed_lr50", "preds": None, "model": "distmult", "lr": 0.01, "split": True,
             "split_args": ["--train-frac", "0.5", "--valid-frac", "0.25"]},
    "transe": {"proc": PROC, "preds": PROC / "preds_transe", "model": "transe", "lr": 0.01, "split": False},
    "complex": {"proc": PROC, "preds": PROC / "preds_complex", "model": "complex", "lr": 0.1, "split": False},
    "distmult_lr01": {"proc": PROC, "preds": PROC / "preds_distmult_lr01", "model": "distmult", "lr": 0.1,
                      "split": False},
    # Larger candidate pools: the same DistMult model keeps the top-10 / top-20 candidates of every query
    # (data/processed/preds_top10, data/processed/preds_top20) instead of the top-5 of the main experiment.
    "top10": {"proc": PROC, "preds": PROC / "preds_top10", "model": "distmult", "lr": 0.01, "split": False,
              "topk": 10},
    "top20": {"proc": PROC, "preds": PROC / "preds_top20", "model": "distmult", "lr": 0.01, "split": False,
              "topk": 20},
    # Leakage-controlled holdout (04_build_all.py --strict): implied validation and test triples are observed.
    "strict": {"proc": ROOT / "data/processed_strict", "preds": None, "model": "distmult", "lr": 0.01, "split": True,
               "split_args": ["--strict"]},
}


def run(cmd, env, log):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write("$ " + " ".join(str(c) for c in cmd) + "\n")
        f.flush()
        subprocess.run([str(c) for c in cmd], cwd=CODE, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args or args[0] not in VARIANTS:
        sys.exit(__doc__)
    v = VARIANTS[args[0]]
    out = TABLES / args[0]
    (out / "logs").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LPDP_PROC=str(v["proc"]), LPDP_PREDS=str(v["preds"] or v["proc"] / "preds"),
               LPDP_TABLES=str(out))
    py = sys.executable
    if "--skip-train" not in sys.argv:
        if v["split"]:
            cmd = [py, "04_build_all.py", "--out", v["proc"]] + list(v.get("split_args", []))
            run(cmd, env, out / "logs/04_build_all.txt")
        cmd = [py, "05_kgc.py", "--model", v["model"], "--lr", v["lr"], "--data", v["proc"], "--preds", env["LPDP_PREDS"]]
        if v.get("topk"):
            cmd += ["--topk", str(v["topk"])]
        run(cmd, env, out / "logs/05_kgc.txt")
    run([py, "07_experiments.py", "main", "recovery"], env, out / "logs/07_experiments.txt")
    run([py, "11_submission_supplement.py", "seeds", "calib", "expreal"], env, out / "logs/11_submission_supplement.txt")
    run([py, "13_selection_gain.py", "4"], env, out / "logs/13_selection_gain.txt")
    print(f"variant {args[0]} done: {out}")


if __name__ == "__main__":
    main()
