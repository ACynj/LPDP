#!/usr/bin/env python3
"""Repeat the "random selection with 100 seeds" experiment under other risk budgets B: does the gain of
confidence-aware selection grow as the budget tightens?

Motivation: when the number of acyclic candidates is at most B, every selection order selects all of them, and LPDP
and random selection coincide by construction (about 70% of the instances at B=4). The smaller the budget, the more
instances have room to select, and the more useful confidence-aware selection should be. This script reuses the
procedure of 11_submission_supplement.py and only replaces the risk budget by the value given on the command line;
the results are written to results/tables/budget_B<B>/ under the same file names.

Usage: python3 14_budget_vs_random.py 1 2          # B=1 and B=2, 100 seeds each
      python3 14_budget_vs_random.py 1 2 --summary-only   # no rerun; rebuild the summary from the existing runs"""
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("sup", HERE / "11_submission_supplement.py")
sup = importlib.util.module_from_spec(spec)
sys.modules["sup"] = sup                   # multiprocessing dispatch refers to functions by module name, so register it first
spec.loader.exec_module(sup)

if __name__ == "__main__":
    only_summary = "--summary-only" in sys.argv          # only rebuild the summary from the existing random_seeds_long.csv
    for arg in [a for a in sys.argv[1:] if not a.startswith("--")] or ["2"]:
        sup.B = int(arg)
        base = Path(os.environ.get("LPDP_TABLES") or HERE.parent / "results" / "tables")
        sup.TAB = base / f"budget_B{sup.B}"
        sup.TAB.mkdir(parents=True, exist_ok=True)
        print(f"===== B={sup.B}", flush=True)
        (sup.summarise_seeds if only_summary else sup.run_random_seeds)()
