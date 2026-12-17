#!/usr/bin/env python3
"""Planning baselines adapted from published methods, evaluated on the plan graphs of the main experiment (K = 3).

  ilp   Curriculum planning by integer linear programming (Charoenruengkit, 2018): prerequisite relations are
        certain inputs; every node is assigned to exactly one of S semesters, at most K per semester, every
        prerequisite strictly earlier, and S is minimal. Solved with HiGHS (scipy.optimize.milp) by testing
        S = L, L + 1, ... upwards (L = lower bound of Proposition 1 of the paper); the first feasible S is the
        optimum. Time limit per feasibility test: 30 s.
  cp    Critical-path list scheduling (classic list scheduling for precedence-constrained jobs on identical
        machines): semester by semester, the ready nodes with the longest remaining prerequisite chain
        (bottom level) are placed first, ties by node name.
  lpdp  The scheduler of LPDP (two list schedules of the same graph, level first and critical path first; the
        shorter one is kept).

Sequence generators (learning path recommenders that output one sequence):
  path  The paradigm of Shi et al. (2020) and Nabizadeh et al. (2020): prerequisites are followed back from the
        goal and one sequence is returned. Without learner data and learning-object metadata, the sequence that
        covers the most of the goal's prerequisites is the longest prerequisite chain to the goal. Measured:
        coverage (share of the plan nodes on the chain) and length (one node per semester).
  aco   The paradigm of Zheng et al. (2025): ant colony optimization over prerequisite-respecting sequences that
        contain the whole plan; an ant takes, one at a time, a node whose prerequisites are all placed, with
        probability proportional to tau^alpha * eta^beta (eta = remaining prerequisite chain + 1); the sequence
        is packed into semesters by first fit under the capacity K; the makespan is minimised with an ACS-style
        pheromone update. Budget 50 ants x 200 iterations = 10,000 sequences, as for the metaheuristics.

All schedulers receive the same cycle-free plan graph (the observed skeleton plus the completed edges that
LPDP selected), so that only the scheduling stage differs. Instances: the 30 sampled goals of the nine graphs
(the scheduling comparison uses the six chain-type graphs; cover-type plans are optimal by construction).
Inputs: B = 4 (the completed edges selected by LPDP) and, for the scheduling comparison, B = 0 (observed only).

Writes results/tables/published/scheduling.csv (one row per instance and input)
        results/tables/published/scheduling_summary.csv (means per graph and input)
        results/tables/published/paths.csv (one row per instance)
        results/tables/published/paths_summary.csv (means per graph)
Usage: python3 20_published_baselines.py [K] [--time-limit 30] [--procs 40] [--skip-sched] [--skip-paths]"""
import csv
import heapq
import os
import random
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

from lpdp import (CHAIN_RELS, COVER_RELS, PROC, build_chain_instance, build_cover_instance, plan_chain,
                  plan_cover, load, fit_calib, set_calib)

RES = Path(__file__).resolve().parent.parent / "results"
TAB = Path(os.environ.get("LPDP_TABLES") or RES / "tables") / "published"
TAB.mkdir(parents=True, exist_ok=True)

GRAPHS = ["edu_dm", "edu_geo", "edu_phy", "edu_pre", "edu_course", "edu_course_tc"]
D = 2


def sample_targets(triples, m=30, seed=0, kind="chain"):
    """The same sampling rule as 07_experiments.sample_targets (first m distinct heads of the test queries)."""
    import random
    heads = [h for h, r, t in triples["test"] if r in (CHAIN_RELS if kind == "chain" else COVER_RELS)]
    rng = random.Random(seed)
    rng.shuffle(heads)
    out, seen = [], set()
    for h in heads:
        if h not in seen:
            seen.add(h)
            out.append(h)
        if len(out) >= m:
            break
    return out


def levels(nodes, edges):
    succ, pred = defaultdict(list), defaultdict(list)
    for u, v in edges:
        succ[u].append(v)
        pred[v].append(u)
    indeg = {n: len(pred[n]) for n in nodes}
    dq = [n for n in nodes if indeg[n] == 0]
    order = []
    while dq:
        u = dq.pop()
        order.append(u)
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                dq.append(v)
    assert len(order) == len(nodes), "the plan graph must be acyclic"
    top = {n: 0 for n in nodes}          # longest chain of predecessors (in nodes before v)
    for u in order:
        for v in succ[u]:
            top[v] = max(top[v], top[u] + 1)
    bot = {}
    for u in reversed(order):
        bot[u] = max((bot[w] + 1 for w in succ[u]), default=0)
    return top, bot, succ, pred, order


def cp_schedule(nodes, edges, K):
    """Critical-path list scheduling: ready nodes with the largest bottom level first."""
    top, bot, succ, pred, _ = levels(nodes, edges)
    pend = {n: len(pred[n]) for n in nodes}
    ready = [(-bot[n], n) for n in nodes if pend[n] == 0]
    heapq.heapify(ready)
    plan, s = {}, 1
    while ready:
        taken = []
        while ready and len(taken) < K:
            taken.append(heapq.heappop(ready)[1])
        for v in taken:
            plan[v] = s
        for v in taken:
            for w in succ[v]:
                pend[w] -= 1
                if pend[w] == 0:
                    heapq.heappush(ready, (-bot[w], w))
        s += 1
    return plan, max(plan.values())


def ilp_feasible(nodes, edges, K, S, time_limit):
    """Is there a schedule of S semesters? Time-indexed 0-1 model x[v, s] = 1 iff v is placed in semester s.
    Variables are restricted to the window top(v) + 1 <= s <= S - bot(v). Returns 'feasible', 'infeasible' or
    'unknown' (time limit)."""
    top, bot, _, _, _ = levels(nodes, edges)
    var, index = [], {}
    for v in nodes:
        for s in range(top[v] + 1, S - bot[v] + 1):
            index[(v, s)] = len(var)
            var.append((v, s))
    nv = len(var)
    rows, cols, vals, lb, ub = [], [], [], [], []

    def add(entries, lo, hi):
        r = len(lb)
        for j, x in entries:
            rows.append(r)
            cols.append(j)
            vals.append(x)
        lb.append(lo)
        ub.append(hi)

    for v in nodes:                                              # every node in exactly one semester
        add([(index[(v, s)], 1.0) for s in range(top[v] + 1, S - bot[v] + 1) if (v, s) in index], 1, 1)
    for s in range(1, S + 1):                                    # capacity
        add([(index[(v, s)], 1.0) for v in nodes if (v, s) in index], 0, K)
    for u, v in edges:                                           # prerequisites strictly earlier
        ent = []
        for s in range(1, S + 1):
            if (v, s) in index:
                ent.append((index[(v, s)], float(s)))
            if (u, s) in index:
                ent.append((index[(u, s)], -float(s)))
        add(ent, 1, np.inf)
    A = coo_matrix((vals, (rows, cols)), shape=(len(lb), nv)).tocsr()
    lo, hi = np.array(lb, dtype=float), np.array(ub, dtype=float)
    # a secondary objective (load early semesters first) gives the branch-and-bound a direction
    c = np.array([s for _, s in var], dtype=float)
    res = milp(c=c, constraints=LinearConstraint(A, lo, hi), integrality=np.ones(nv), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "disp": False, "mip_rel_gap": 0.0})
    if res.status == 2:
        return "infeasible"
    if res.x is not None:                                         # an incumbent: check that it really satisfies the model
        act = A @ res.x
        if np.all(act >= lo - 1e-6) and np.all(act <= hi + 1e-6) and np.all(np.abs(res.x - np.rint(res.x)) < 1e-6):
            return "feasible"
    return "unknown"


def ilp_min_makespan(nodes, edges, K, mk, time_limit):
    """Smallest S with a feasible schedule, searched upwards from the lower bound; mk (the makespan of LPDP) is an
    upper bound. Returns (S, proven, total time, number of tests)."""
    n = len(nodes)
    top, bot, _, _, _ = levels(nodes, edges)
    L = max(top.values()) + 1 if nodes else 0
    low = max(L, -(-n // K))
    t0 = time.time()
    tests = 0
    for S in range(low, mk):
        tests += 1
        st = ilp_feasible(nodes, edges, K, S, time_limit)
        if st == "feasible":
            return S, True, time.time() - t0, tests
        if st == "unknown":
            return None, False, time.time() - t0, tests
    return mk, True, time.time() - t0, tests


def run(K=3, time_limit=30.0):
    rows = []
    for name in GRAPHS:
        meta, triples, preds = load(name)
        set_calib(name, fit_calib(preds))
        for tgt in sample_targets(triples, 30):
            P, P_obs, Q, cand, pool = build_chain_instance(name, meta, triples, preds, tgt)
            for B in (4, 0):
                st = {}
                t0 = time.time()
                plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(P, P_obs, Q, cand, tgt, D, B, K, T=None,
                                                                   mode="calib", state=st)
                t_lpdp = time.time() - t0
                nodes, P2 = sorted(st["needed"]), st["P"]
                dag = [(u, v) for (u, v) in P2 if u in st["needed"] and v in st["needed"]]
                top, bot, _, _, _ = levels(nodes, dag)
                L = max(top.values()) + 1
                low = max(L, -(-len(nodes) // K))
                t0 = time.time()
                _, mk_cp = cp_schedule(nodes, dag, K)
                t_cp = time.time() - t0
                S, proven, t_ilp, tests = ilp_min_makespan(nodes, dag, K, mk, time_limit)
                rows.append({"graph": name, "goal": tgt, "B": B, "K": K, "nodes": len(nodes), "edges": len(dag),
                             "lower_bound": low, "Mstar": Mstar, "makespan_lpdp": mk, "makespan_cp": mk_cp,
                             "makespan_ilp": "" if S is None else S, "ilp_proven": int(proven), "ilp_tests": tests,
                             "time_lpdp_ms": round(t_lpdp * 1e3, 3), "time_cp_ms": round(t_cp * 1e3, 3),
                             "time_ilp_s": round(t_ilp, 3)})
                print(f"[{name}] goal={tgt[:28]:28s} B={B} n={len(nodes):4d} LB={low:3d} M*={Mstar:3d} "
                      f"LPDP={mk:3d} CP={mk_cp:3d} ILP={S} proven={proven} ({t_ilp:.1f}s)", flush=True)
    with open(TAB / "scheduling.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summ = []
    for name in GRAPHS:
        for B in (4, 0):
            rs = [r for r in rows if r["graph"] == name and r["B"] == B]
            if not rs:
                continue
            solved = [r for r in rs if r["makespan_ilp"] != ""]
            summ.append({"graph": name, "B": B, "K": K, "instances": len(rs), "ilp_solved": len(solved),
                         "nodes_mean": round(sum(r["nodes"] for r in rs) / len(rs), 1),
                         "makespan_lpdp": round(sum(r["makespan_lpdp"] for r in rs) / len(rs), 2),
                         "makespan_cp": round(sum(r["makespan_cp"] for r in rs) / len(rs), 2),
                         "makespan_ilp": round(sum(int(r["makespan_ilp"]) for r in solved) / len(solved), 2) if solved else "",
                         "lpdp_optimal": sum(int(r["makespan_lpdp"]) == int(r["makespan_ilp"]) for r in solved),
                         "cp_optimal": sum(int(r["makespan_cp"]) == int(r["makespan_ilp"]) for r in solved),
                         "lpdp_gap_max": max(int(r["makespan_lpdp"]) - int(r["makespan_ilp"]) for r in solved) if solved else "",
                         "cp_gap_max": max(int(r["makespan_cp"]) - int(r["makespan_ilp"]) for r in solved) if solved else "",
                         "time_lpdp_ms": round(sum(r["time_lpdp_ms"] for r in rs) / len(rs), 3),
                         "time_cp_ms": round(sum(r["time_cp_ms"] for r in rs) / len(rs), 3),
                         "time_ilp_s": round(sum(r["time_ilp_s"] for r in rs) / len(rs), 3)})
    with open(TAB / "scheduling_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)
    print("\n=== summary (K = %d) ===" % K)
    for s in summ:
        print(s)



# ---------------------------------------------------------------- sequence generators
ALL_GRAPHS = [("edu_dm", "chain"), ("edu_geo", "chain"), ("edu_phy", "chain"), ("edu_pre", "chain"),
              ("edu_course", "chain"), ("edu_course_tc", "chain"), ("onet_job", "cover"), ("onet_job35", "cover"),
              ("esco_job", "cover")]


def plan_graph(name, kind, meta, triples, preds, tgt, B, K):
    """(nodes, dag, makespan, planning time) of LPDP for one instance; dag holds prerequisite -> successor."""
    if kind == "chain":
        P, P_obs, Q, cand, pool = build_chain_instance(name, meta, triples, preds, tgt)
        st = {}
        t0 = time.time()
        plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(P, P_obs, Q, cand, tgt, D, B, K, T=None, state=st)
        dt = time.time() - t0
        needed = st["needed"]
        return sorted(needed), [(u, v) for (u, v) in st["P"] if u in needed and v in needed], mk, dt
    _, _, Q, cand, pool = build_cover_instance(name, meta, triples, preds, tgt)
    t0 = time.time()
    plan, edges, cmp_edges, ok, mk, Mstar = plan_cover(Q, cand, tgt, B, K, T=None)
    dt = time.time() - t0
    nodes = sorted(plan)
    return nodes, [(r, tgt) for r in nodes if r != tgt], mk, dt


def longest_chain(nodes, dag, target):
    """The longest prerequisite chain ending at the target (the most complete single sequence)."""
    top, bot, succ, pred, _ = levels(nodes, dag)
    chain = [target]
    while pred[chain[-1]]:
        chain.append(max(pred[chain[-1]], key=lambda u: (top[u], u)))
    return list(reversed(chain))


def first_fit(seq, pred, K):
    """Pack a prerequisite-respecting sequence into semesters: every node goes to the earliest semester after its
    prerequisites that still has a free slot."""
    sem, load = {}, defaultdict(int)
    for v in seq:
        s = 1 + max((sem[u] for u in pred[v]), default=0)
        while load[s] >= K:
            s += 1
        sem[v] = s
        load[s] += 1
    return sem


def aco_sequence(nodes, dag, K, n_ants=50, iterations=200, alpha=1.0, beta=2.0, rho=0.1, seed=0):
    """Ant colony optimization over prerequisite-respecting sequences (see the module docstring).
    Returns (best makespan, sequences constructed)."""
    top, bot, succ, pred, _ = levels(nodes, dag)
    rng = random.Random(seed)
    tau = {v: 1.0 for v in nodes}                      # pheromone: desirability of taking the node early
    eta = {v: float(bot[v] + 1) for v in nodes}        # heuristic: length of the remaining prerequisite chain
    indeg = {v: len(pred[v]) for v in nodes}

    def construct(greedy):
        pend, avail, seq = dict(indeg), [v for v in nodes if indeg[v] == 0], []
        while avail:
            if greedy:
                v = max(avail, key=lambda x: tau[x] ** alpha * eta[x] ** beta)
            else:
                w = [tau[x] ** alpha * eta[x] ** beta for x in avail]
                r = rng.random() * sum(w)
                v = avail[-1]
                for x, wx in zip(avail, w):
                    r -= wx
                    if r <= 0:
                        v = x
                        break
            seq.append(v)
            avail.remove(v)
            for w in succ[v]:
                pend[w] -= 1
                if pend[w] == 0:
                    avail.append(w)
        return seq

    best = construct(True)
    best_mk = max(first_fit(best, pred, K).values())
    n = 1
    for _ in range(iterations):
        it_best, it_mk = None, None
        for _ in range(n_ants):
            seq = construct(False)
            mk = max(first_fit(seq, pred, K).values())
            n += 1
            if it_mk is None or mk < it_mk:
                it_best, it_mk = seq, mk
        if it_mk < best_mk:
            best, best_mk = it_best, it_mk
        for v in nodes:                                # evaporation towards the best makespan found
            tau[v] = (1 - rho) * tau[v] + rho / best_mk
        for i, v in enumerate(best):                   # reinforcement of the best sequence, front first
            tau[v] += rho * (len(best) - i) / len(best) / best_mk
    return best_mk, n


def _aco_graph_job(args):
    """Worker: ant colony sequences for the sampled goals of one chain-type graph (one value of B)."""
    name, B, K = args
    meta, triples, preds = load(name)
    set_calib(name, fit_calib(preds))
    out = []
    for tgt in sample_targets(triples, 30):
        nodes, dag, mk, dt = plan_graph(name, "chain", meta, triples, preds, tgt, B, K)
        t0 = time.time()
        mk_aco, n_seq = aco_sequence(nodes, dag, K)
        out.append({"graph": name, "goal": tgt, "B": B, "plan_nodes": len(nodes), "makespan_lpdp": mk,
                    "time_lpdp_ms": round(dt * 1e3, 3), "makespan_aco": mk_aco, "aco_sequences": n_seq,
                    "time_aco_s": round(time.time() - t0, 3)})
        print(f"[aco] {name} B={B} goal={tgt[:28]:28s} n={len(nodes):4d} LPDP={mk:3d} ACO={mk_aco:3d} ({out[-1]['time_aco_s']:.1f}s)",
              flush=True)
    return out


def run_paths(K=3, procs=40):
    rows = []
    for name, kind in ALL_GRAPHS:
        meta, triples, preds = load(name)
        set_calib(name, fit_calib(preds))
        rels = CHAIN_RELS if kind == "chain" else COVER_RELS
        for tgt in sample_targets(triples, 30, kind=kind):
            nodes, dag, mk, dt = plan_graph(name, kind, meta, triples, preds, tgt, 4, K)
            if kind == "chain":
                chain = longest_chain(nodes, dag, tgt)
            else:
                chain = [v for v in nodes if v != tgt] + [tgt]      # a flat sequence of the required items
            rows.append({"graph": name, "goal": tgt, "K": K, "plan_nodes": len(nodes), "makespan_lpdp": mk,
                         "time_lpdp_ms": round(dt * 1e3, 3), "chain_nodes": len(chain),
                         "coverage": round(len(chain) / len(nodes), 4), "semesters_chain": len(chain)})
    with open(TAB / "paths.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    jobs = [(name, B, K) for name in GRAPHS for B in (4, 0)]
    aco = []
    with Pool(min(procs, len(jobs))) as pool:
        for part in pool.imap_unordered(_aco_graph_job, jobs):
            aco.extend(part)
    with open(TAB / "aco.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(aco[0].keys()))
        w.writeheader()
        w.writerows(sorted(aco, key=lambda r: (GRAPHS.index(r["graph"]), r["B"], r["goal"])))
    summ = []
    for name, _ in ALL_GRAPHS:
        rs = [r for r in rows if r["graph"] == name]
        summ.append({"graph": name, "K": K, "instances": len(rs), "plan_nodes": round(sum(r["plan_nodes"] for r in rs) / len(rs), 1),
                     "makespan_lpdp": round(sum(r["makespan_lpdp"] for r in rs) / len(rs), 2),
                     "chain_nodes": round(sum(r["chain_nodes"] for r in rs) / len(rs), 2),
                     "coverage": round(sum(r["coverage"] for r in rs) / len(rs), 4),
                     "semesters_chain": round(sum(r["semesters_chain"] for r in rs) / len(rs), 2)})
    for s in summ:
        for B in (4, 0):
            rs = [r for r in aco if r["graph"] == s["graph"] and r["B"] == B]
            if rs:
                s[f"makespan_aco_B{B}"] = round(sum(r["makespan_aco"] for r in rs) / len(rs), 2)
                s[f"aco_equals_lpdp_B{B}"] = sum(r["makespan_aco"] == r["makespan_lpdp"] for r in rs)
                s[f"aco_shorter_B{B}"] = sum(r["makespan_aco"] < r["makespan_lpdp"] for r in rs)
                s[f"time_aco_s_B{B}"] = round(sum(r["time_aco_s"] for r in rs) / len(rs), 3)
                s[f"time_lpdp_ms_B{B}"] = round(sum(r["time_lpdp_ms"] for r in rs) / len(rs), 3)
    with open(TAB / "paths_summary.csv", "w", newline="", encoding="utf-8") as f:
        keys = sorted({k for s in summ for k in s}, key=lambda k: (k not in ("graph", "K", "instances"), k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summ)
    print("\n=== sequence generators (K = %d) ===" % K)
    for s in summ:
        print(s)


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    K = int(args[0]) if args else 3
    tl = float(sys.argv[sys.argv.index("--time-limit") + 1]) if "--time-limit" in sys.argv else 30.0
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 40
    if "--skip-paths" not in sys.argv:
        run_paths(K, procs)
    if "--skip-sched" not in sys.argv:
        run(K, tl)
