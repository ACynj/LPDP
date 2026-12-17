#!/usr/bin/env python3
"""LPDP supplementary experiments:
(1) Structural baselines: TopoGreedy (B=0, pure topological packing without completion) and NoBudget (B=100000,
    every acyclic completed edge without a budget), compared with LPDP / LPDP-uncalibrated / Random;
(2) Risk-budget sensitivity: B in {0, 2, 4, 6, 8};
(3) Planning time and plan size on the real graphs;
(4) Relation between the number of semesters and two reference values (makespan bound).
Writes results/tables/{baselines,B_sensitivity,realgraph_cost,makespan_bound}.csv"""
import csv
import os
import random
import time
from collections import defaultdict
from pathlib import Path

from lpdp import (CHAIN_RELS, COVER_RELS, PROC, build_chain_instance,
                  build_cover_instance, plan_chain, plan_cover, verify_edges,
                  load, fit_calib, set_calib)

RES = Path(__file__).resolve().parent.parent / "results"
TAB = Path(os.environ.get("LPDP_TABLES") or RES / "tables")   # output directory of the result tables
TAB.mkdir(parents=True, exist_ok=True)

SEED = 0
GRAPHS = [("edu_dm", "chain"), ("edu_geo", "chain"), ("edu_phy", "chain"),
          ("edu_pre", "chain"), ("edu_course", "chain"), ("edu_course_tc", "chain"),
          ("onet_job", "cover"), ("onet_job35", "cover"), ("esco_job", "cover")]
D, B, K = 2, 4, 3


def sample_targets(triples, kind, m=30):
    rels = CHAIN_RELS if kind == "chain" else COVER_RELS
    heads = [h for h, r, t in triples["test"] if r in rels]
    rng = random.Random(SEED)
    rng.shuffle(heads)
    out, seen = [], set()
    for h in heads:
        if h not in seen:
            seen.add(h)
            out.append(h)
        if len(out) >= m:
            break
    return out


def cmp_hit_rate(cmp_edges, pool, kind):
    rels = CHAIN_RELS if kind == "chain" else COVER_RELS
    if not cmp_edges:
        return None
    if kind == "chain":
        hits = sum(1 for u, v in cmp_edges if any((v, r, u) in pool for r in rels))
    else:
        hits = sum(1 for u, v in cmp_edges if any((u, r, v) in pool for r in rels))
    return hits / len(cmp_edges)


def plan_one(name, meta, triples, preds, tgt, kind, Bv, mode):
    if kind == "chain":
        P, P_obs, Q, cand, pool = build_chain_instance(name, meta, triples, preds, tgt)
        plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(
            P, P_obs, Q, cand, tgt, D, Bv, K, T=None, mode=mode)
        R, *_ = verify_edges(edges, P_obs, pool, CHAIN_RELS)
    else:
        _, _, Q, cand, pool = build_cover_instance(name, meta, triples, preds, tgt)
        plan, edges, cmp_edges, ok, mk, Mstar = plan_cover(
            Q, cand, tgt, Bv, K, T=None, mode=mode)
        obs = {(g, r) for g, rel, r in triples["train"] if rel in COVER_RELS}
        R, *_ = verify_edges(edges, obs, pool, COVER_RELS, cover=True)
    cr = cmp_hit_rate(cmp_edges, pool, kind)
    return R, cr, mk, len(edges), len(cmp_edges)


def run_baselines():
    """TopoGreedy: B=0 (observed skeleton only); NoBudget: B=100000 (all acyclic candidates)."""
    rows = []
    for name, kind in GRAPHS:
        meta, triples, preds = load(name)
        set_calib(name, fit_calib(preds))
        targets = sample_targets(triples, kind)
        for method, Bv, mode in [("TopoGreedy", 0, "calib"),
                                 ("NoBudget", 100000, "calib")]:
            rs, srs, mks, crs, es = [], [], [], [], []
            for tgt in targets:
                R, cr, mk, nedge, ncmp = plan_one(name, meta, triples, preds, tgt, kind, Bv, mode)
                rs.append(R)
                srs.append(1)
                mks.append(mk)
                es.append(nedge)
                if cr is not None:
                    crs.append(cr)
            n = len(rs)
            rows.append({"graph": name, "method": method, "n": n,
                         "avg_R": round(sum(rs) / n, 3),
                         "avg_cmpR": round(sum(crs) / len(crs), 3) if crs else "",
                         "avg_makespan": round(sum(mks) / n, 2),
                         "avg_edges": round(sum(es) / n, 1)})
        print(f"[baselines] {name} done", flush=True)
    with open(TAB / "baselines.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_B_sensitivity():
    """B in {0, 2, 4, 6, 8} on three representative graphs: reliability, hit rate, semesters and edges."""
    rows = []
    for name, kind in [("edu_course_tc", "chain"), ("onet_job", "cover"), ("esco_job", "cover")]:
        meta, triples, preds = load(name)
        set_calib(name, fit_calib(preds))
        targets = sample_targets(triples, kind)
        for Bv in (0, 2, 4, 6, 8):
            rs, mks, crs, es = [], [], [], []
            for tgt in targets:
                R, cr, mk, nedge, ncmp = plan_one(name, meta, triples, preds, tgt, kind, Bv, "calib")
                rs.append(R)
                mks.append(mk)
                es.append(nedge)
                if cr is not None:
                    crs.append(cr)
            rows.append({"graph": name, "B": Bv,
                         "avg_R": round(sum(rs) / len(rs), 3),
                         "avg_cmpR": round(sum(crs) / len(crs), 3) if crs else "",
                         "avg_makespan": round(sum(mks) / len(mks), 2),
                         "avg_edges": round(sum(es) / len(es), 1)})
        print(f"[B-sens] {name} done", flush=True)
    with open(TAB / "B_sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_realgraph_cost():
    """Nine real graphs: graph size (entities / triples), mean planning time and mean plan size."""
    rows = []
    for name, kind in GRAPHS:
        meta, triples, preds = load(name)
        set_calib(name, fit_calib(preds))
        ents = set()
        ntri = 0
        for split in ("train", "valid", "test"):
            for h, r, t in triples[split]:
                ents.add(h)
                ents.add(t)
                ntri += 1
        targets = sample_targets(triples, kind)
        t0 = time.time()
        sizes = []
        for tgt in targets:
            R, cr, mk, nedge, ncmp = plan_one(name, meta, triples, preds, tgt, kind, B, "calib")
            sizes.append(nedge)
        tms = (time.time() - t0) / len(targets) * 1000
        rows.append({"graph": name, "entities": len(ents), "triples": ntri,
                     "avg_plan_ms": round(tms, 2),
                     "avg_plan_edges": round(sum(sizes) / len(sizes), 1)})
        print(f"[cost] {name} done", flush=True)
    with open(TAB / "realgraph_cost.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _longest_chain(P, plan):
    """Length of the longest chain of prerequisite edges inside the plan (number of nodes)."""
    succ = defaultdict(list)
    for (u, v) in P:
        if u in plan and v in plan:
            succ[u].append(v)
    memo = {}

    def h(x):
        while x not in memo:
            memo[x] = 0
            memo[x] = 1 + max((h(w) for w in succ[x]), default=0)
        return memo[x]
    return max((h(v) for v in plan), default=0)


def run_makespan_bound():
    """Number of semesters versus two reference values (six chain-type graphs, K in {3, 5}, three selection modes,
    30 targets each): M* = sum over levels of ceil(w_l/K) is the semester count of strict layer-by-layer packing (an
    attainable upper bound); L = max{longest chain length, ceil(|V|/K)} is a lower bound on the semester count of any
    feasible plan. Counts the instances whose makespan equals either value."""
    rows = []
    for name in ["edu_dm", "edu_geo", "edu_phy", "edu_pre", "edu_course", "edu_course_tc"]:
        meta, triples, preds = load(name)
        set_calib(name, fit_calib(preds))
        targets = sample_targets(triples, "chain")
        c = defaultdict(int)
        for tgt in targets:
            P, P_obs, Q, cand, pool = build_chain_instance(name, meta, triples, preds, tgt)
            for K in (3, 5):
                for mode in ("calib", "raw", "random"):
                    plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(
                        P, P_obs, Q, cand, tgt, D, B, K, T=None, mode=mode)
                    assert ok and mk <= Mstar
                    lb = max(_longest_chain(P, plan), -(-len(plan) // K))
                    c["instances"] += 1
                    c["mk_eq_M"] += mk == Mstar
                    c["mk_lt_M"] += mk < Mstar
                    c["mk_eq_LB"] += mk == lb
                    c["M_gt_LB"] += Mstar > lb
                    c["max_gap"] = max(c["max_gap"], Mstar - mk)
        rows.append({"graph": name, **c})
        print(f"[mkbound] {name} {dict(c)}", flush=True)
    with open(TAB / "makespan_bound.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["baselines", "B_sensitivity", "realgraph_cost"]
    for w in which:
        {"baselines": run_baselines, "B_sensitivity": run_B_sensitivity,
         "realgraph_cost": run_realgraph_cost, "makespan_bound": run_makespan_bound}[w]()
    print("supplement experiments done")
