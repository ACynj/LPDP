#!/usr/bin/env python3
"""Case study of the paper: the learning path plan for the target Synthetic_division on the EduCourse graph
(K=3, B=4, D=2) before and after failure recovery.

Entity names in the graph use underscores for spaces (e.g. Synthetic_division); they are printed with spaces.

Same procedure as run_recovery in 07_experiments.py: plan with LPDP, verify the completed edges on the held-out set,
then run failure recovery (at most 3 rounds in total). Writes results/tables/case_study.csv
(semester | plan before recovery | plan after recovery) and prints the numbers of nodes, edges and completed edges,
the verification results and the reliability, for checking the description in the paper."""
import csv
import os
from pathlib import Path

from lpdp import (CHAIN_RELS, build_chain_instance, fit_calib, failed_of, load, plan_chain,
                  recover_chain, set_calib, verify_edges)

OUT = Path(os.environ.get("LPDP_TABLES") or Path(__file__).resolve().parent.parent / "results/tables") / "case_study.csv"
NAME, TARGET = "edu_course", "Synthetic_division"
D, B, K = 2, 4, 3


def semester_nodes(plan):
    """Semester assignment of the plan {node: semester} -> {semester: [nodes]} (sorted by name within a semester)."""
    out = {}
    for node, s in plan.items():
        out.setdefault(s, []).append(node)
    return {s: sorted(x.replace("_", " ") for x in v) for s, v in out.items()}     # entity names use underscores in the graph and spaces in the paper


def main():
    meta, triples, preds = load(NAME)
    set_calib(NAME, fit_calib(preds))
    P, P_obs, Q, cand, pool = build_chain_instance(NAME, meta, triples, preds, TARGET)
    plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(P, P_obs, Q, cand, TARGET, D, B, K, T=None, mode="calib")
    R0 = verify_edges(edges, P_obs, pool, CHAIN_RELS)[0]
    failed = failed_of(cmp_edges, pool, CHAIN_RELS)
    print(f"Target {TARGET}: {len(plan)} nodes, {mk} semesters, {len(edges)} edges, "
          f"of which {len(cmp_edges)} are completed edges; reliability before recovery {R0:.3f}")
    for e in cmp_edges:
        print(f"  completed edge {e[0]} -> {e[1]}: {'hit' if e not in failed else 'miss'}")
    bad, cur, plan2, edges2, refills = set(), cmp_edges, plan, edges, []
    for _ in range(3):                       # at most 3 recovery rounds: verify -> delete the failed edges -> refill (confidence >= 0.5) -> reschedule
        plan2, edges2, cur, ok2, mk2, kept, refill = recover_chain(
            P, P_obs, Q, cand, TARGET, D, B, K, len(plan) + 2, cur, failed, bad)
        refills += refill
        failed = failed_of(cur, pool, CHAIN_RELS)
        if not failed:
            break
    for e in refills:
        print(f"  refilled {e[0]} -> {e[1]} (confidence {e[2]:.3f})")
    R1 = verify_edges(edges2, P_obs, pool, CHAIN_RELS)[0]
    before, after = semester_nodes(plan), semester_nodes(plan2)
    print(f"After recovery: {len(plan2)} nodes, {max(plan2.values())} semesters, {len(edges2)} edges, reliability {R1:.3f}, plan feasible {ok2}")
    removed = sorted(set(sum(before.values(), [])) - set(sum(after.values(), [])))
    print("Removed nodes:", removed)
    rows = []
    for s in range(1, max(max(before), max(after)) + 1):
        b = ", ".join(before.get(s, [])) or "-"
        a = ", ".join(after.get(s, [])) or "-"
        if a == b:
            a = "unchanged"
        rows.append([s, b, a])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["semester", "before_recovery", "after_recovery"])
        w.writerows(rows)
    for r in rows:
        print(" | ".join(str(x) for x in r))


if __name__ == "__main__":
    main()
