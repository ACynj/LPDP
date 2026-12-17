#!/usr/bin/env python3
"""LPDP versus metaheuristic baselines (genetic algorithm, GA; ant colony optimization, ACO).

Comparison setting: the same solution space, the same objective and the same scheduler as LPDP.
  - Solution space: at most B completed edges from the same candidate pool, without introducing a cycle;
  - Objective: maximize the sum of the calibrated confidences of the selected completed edges (the same selection
    sub-problem as in Proposition 3 and the ILP check);
  - Scheduling: once the metaheuristic has chosen the completed edges, they go through exactly the same layered
    packing scheduler and held-out verification as LPDP, so that the difference comes from the selection only;
  - Budget: GA population 50 x 200 generations, ACO 50 ants x 200 iterations (10 000 solution constructions each),
    and a 5x budget is run additionally to check convergence.
GA: integer encoding (a chromosome holds B candidate indices), tournament selection, uniform crossover, position
    mutation; infeasible solutions are repaired.
ACO: roulette-wheel construction with tau^alpha * eta^beta (eta is the calibrated confidence), pheromone evaporation
    and iteration-best reinforcement.

Usage: python3 09_metaheuristic.py sanity | tune | main [processes] | time [processes] | summary
Writes results/tables/metaheuristic_{detail,summary,tuning,timing}.csv"""
import csv
import os
import random
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from lpdp import (CHAIN_RELS, COVER_RELS, build_chain_instance, build_cover_instance,
                  plan_chain, plan_cover, verify_edges, load, fit_calib, set_calib,
                  horizon_closure_obs, would_cycle, select_candidates, ilp_opt,
                  break_cycles, _plan_valid)

RES = Path(__file__).resolve().parent.parent / "results"
TAB = Path(os.environ.get("LPDP_TABLES") or RES / "tables")   # output directory of the result tables
TAB.mkdir(parents=True, exist_ok=True)

SEED = 0
GRAPHS = [("edu_dm", "chain"), ("edu_geo", "chain"), ("edu_phy", "chain"),
          ("edu_pre", "chain"), ("edu_course", "chain"), ("edu_course_tc", "chain"),
          ("onet_job", "cover"), ("onet_job35", "cover"), ("esco_job", "cover")]
D, B, K = 2, 4, 3
SEEDS = 5
POP, GENS = 50, 200                       # 10 000 solution constructions
CFG_FILE = TAB / "metaheuristic_config.json"
CFG = {"ga": dict(pm=0.2, tourn=2), "aco": dict(alpha=1.0, beta=2.0, rho=0.2)}
# The configurations of the grid often give exactly the same result (all reach the exact optimum); when the best
# configurations tie, the commonly used values reported in the paper are taken instead of the first of the grid, so
# that the tuning step selects the same configuration in any environment (otherwise the choice among ties would
# depend on floating-point last digits and the parameters of the main comparison would change).
PREFERRED = {"ga": dict(pm=0.2, tourn=2), "aco": dict(alpha=1.0, beta=2.0, rho=0.1)}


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


# ---------------- Acyclicity test (same semantics as lpdp.would_cycle, accelerated with reachability bitmaps) ----------------

class CycleOracle:
    """Would adding edge u->v create a cycle (equivalently, is u reachable from v along P + S)? The reachability bitmap of a node is computed the first time it is needed."""

    def __init__(self, P):
        self.succ = defaultdict(list)
        self.idx, self.desc = {}, {}
        for (u, v) in P:
            self.succ[u].append(v)
            self._reg(u)
            self._reg(v)
        for x in self.idx:                 # nodes that already have an out-edge: marked as not yet computed
            self.desc[x] = None

    def _reg(self, x):
        if x not in self.idx:
            self.idx[x] = len(self.idx)
            self.desc[x] = 1 << self.idx[x]   # a node that does not occur in P is reachable only from itself

    def _d(self, x):
        if x not in self.idx:
            self._reg(x)
        d = self.desc[x]
        if d is None:
            i, succ = self.idx, self.succ
            d = 1 << i[x]
            seen = {x}
            dq = deque([x])
            while dq:
                for y in succ.get(dq.popleft(), ()):
                    if y not in seen:
                        seen.add(y)
                        d |= 1 << i[y]
                        dq.append(y)
            self.desc[x] = d
        return d

    def _has(self, r, x):
        i = self.idx.get(x)
        return i is not None and (r >> i) & 1

    def creates_cycle(self, u, v, S_edges):
        """Is u reachable from v along the forward edges of P + S? A selected completed edge (a, b) can only be traversed after a is reached."""
        r = self._d(v)
        used = [False] * len(S_edges)
        frontier = [v]
        while frontier:
            new = []
            for k, (a, b) in enumerate(S_edges):
                if not used[k] and self._has(r, a):
                    used[k] = True
                    new.append(b)
            for b in new:
                r |= self._d(b)
            frontier = new
        return self._has(r, u)


class NoCycleOracle:
    def creates_cycle(self, u, v, S_edges):
        return False


def greedy_decode(order, eu, ev, bc, oracle, b):
    """Greedily add, in the given order, the candidate edges that create no cycle (at most b)."""
    S, Se = [], []
    for j in order:
        if len(S) >= b:
            break
        if bc[j] or oracle.creates_cycle(eu[j], ev[j], Se):
            continue
        S.append(j)
        Se.append((eu[j], ev[j]))
    return S


# ---------------- Metaheuristics ----------------

def run_ga(eu, ev, cc, bc, oracle, b, rng, pop=POP, gens=GENS, pm=0.2, tourn=2):
    feas = np.flatnonzero(~bc)
    nf = len(feas)
    if nf == 0:
        return [], 0.0
    fl = feas.tolist()
    ri, rd = rng.integers, rng.random
    bc_l = bc.tolist()

    def repair(ch):
        S, Se, used = [], [], set()
        for k in range(b):
            j, ok = ch[k], False
            for _ in range(31):
                if j >= 0 and not bc_l[j] and j not in used and not oracle.creates_cycle(eu[j], ev[j], Se):
                    ok = True
                    break
                j = fl[ri(nf)]
            if ok:
                used.add(j)
                S.append(j)
                Se.append((eu[j], ev[j]))
                ch[k] = j
            else:
                ch[k] = -1
        return ch, S

    def fit(S):
        return (len(S), float(cc[S].sum()) if S else 0.0)

    def tour(P):
        best = P[ri(pop)]
        for _ in range(tourn - 1):
            c = P[ri(pop)]
            if c[1] > best[1]:
                best = c
        return best[0]

    P = []
    for _ in range(pop):
        ch, S = repair([fl[ri(nf)] for _ in range(b)])
        P.append((ch, fit(S)))
    best = max(P, key=lambda x: x[1])
    for _ in range(gens):
        newP = [best]                                   # elitism
        for _ in range(pop - 1):
            p1, p2 = tour(P), tour(P)
            ch = [p1[k] if rd() < 0.5 else p2[k] for k in range(b)]
            for k in range(b):
                if ch[k] < 0 or rd() < pm:
                    ch[k] = fl[ri(nf)]
            ch, S = repair(ch)
            newP.append((ch, fit(S)))
        P = newP
        bt = max(P, key=lambda x: x[1])
        if bt[1] > best[1]:
            best = bt
    return [j for j in best[0] if j >= 0], best[1][1]


def run_aco(eu, ev, cc, bc, oracle, b, rng, ants=POP, iters=GENS, alpha=1.0, beta=2.0, rho=0.2):
    m = len(cc)
    if m == 0:
        return [], 0.0
    tau = np.ones(m)
    eta = cc ** beta
    avail0 = (~bc).astype(float)
    tau_min, rd = 0.01, rng.random
    best_f, best_S = (-1, -1.0), []
    for _ in range(iters):
        ib = None
        for _ in range(ants):
            avail = avail0.copy()
            S, Se = [], []
            for _ in range(b):
                idx = np.flatnonzero(avail)
                if idx.size == 0:
                    break
                w = tau[idx] * eta[idx] if alpha == 1.0 else (tau[idx] ** alpha) * eta[idx]
                cw = np.cumsum(w)
                j = int(idx[min(int(np.searchsorted(cw, rd() * cw[-1])), idx.size - 1)])
                avail[j] = 0.0
                if oracle.creates_cycle(eu[j], ev[j], Se):
                    continue                        # creates a cycle: the edge is tabu for this ant and it resamples
                S.append(j)
                Se.append((eu[j], ev[j]))
            f = (len(S), float(cc[S].sum()) if S else 0.0)
            if f > best_f:
                best_f, best_S = f, S
            if ib is None or f > ib[0]:
                ib = (f, S)
        tau = np.maximum((1.0 - rho) * tau, tau_min)
        if ib[1]:
            tau[ib[1]] += rho * ib[0][1]
    return best_S, best_f[1]


# ---------------- Instances and evaluation ----------------

def prepare(name, meta, triples, preds, tgt, kind):
    if kind == "chain":
        P, P_obs, Q, cand, truth = build_chain_instance(name, meta, triples, preds, tgt)
        needed, _, _ = horizon_closure_obs(P, Q, tgt, D)
        C = [c for c in cand if c[1] in needed]
        oracle = CycleOracle(P)
    else:
        P, P_obs, oracle = {}, set(), NoCycleOracle()
        _, _, Q, cand, truth = build_cover_instance(name, meta, triples, preds, tgt)
        C = list(cand)
    C.sort(key=lambda x: (-x[2], -x[3]))      # same order as the calib mode of LPDP
    eu = [c[0] for c in C]
    ev = [c[1] for c in C]
    cc = np.array([c[2] for c in C], dtype=float)
    bc = np.array([oracle.creates_cycle(u, v, []) for u, v in zip(eu, ev)], dtype=bool)
    return dict(P=P, P_obs=P_obs, Q=Q, cand=cand, truth=truth, kind=kind,
                eu=eu, ev=ev, cc=cc, bc=bc, oracle=oracle)


def plan_with(inst, tgt, chosen=None):
    """Call exactly the same planner as in the main experiment. chosen=None selects the edges of LPDP itself."""
    if inst["kind"] == "chain":
        return plan_chain(inst["P"], inst["P_obs"], inst["Q"], inst["cand"], tgt, D, B, K,
                          T=None, mode="calib", chosen=chosen)
    return plan_cover(inst["Q"], inst["cand"], tgt, B, K, T=None, mode="calib", chosen=chosen)


def metrics(inst, triples, edges):
    if inst["kind"] == "chain":
        return verify_edges(edges, inst["P_obs"], inst["truth"], CHAIN_RELS)
    obs = {(g, r) for g, rel, r in triples["train"] if rel in COVER_RELS}
    return verify_edges(edges, obs, inst["truth"], COVER_RELS, cover=True)


def ilp_objective(inst, tgt, Mstar):
    """Restricted exact-solution protocol of 07_experiments.run_ilp; returns the exact objective value (None when not solvable)."""
    if inst["kind"] != "chain":
        return None
    P, P_obs, Q, cand = inst["P"], inst["P_obs"], inst["Q"], inst["cand"]
    needed, _, _ = horizon_closure_obs(P, Q, tgt, D)
    safe, Pw = [], dict(P)
    for u, v, c, cr in sorted([c for c in cand if c[1] in needed], key=lambda x: -x[2]):
        if would_cycle(Pw, u, v):
            continue
        Pw[(u, v)] = c
        safe.append((u, v, c))
    chosen = ilp_opt(P, P_obs, Q, safe, tgt, D, B, K, Mstar + 2)
    if not chosen:
        return None
    cc_of = {(u, v): c for u, v, c in safe}
    return sum(cc_of[(u, v)] for u, v in chosen)


def search(method, inst, seed, gens=GENS, pop=POP, cfg=None):
    """Return (indices of the selected candidates, objective value, search time in ms)."""
    cfg = cfg or CFG[method]
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    if method == "ga":
        S, obj = run_ga(inst["eu"], inst["ev"], inst["cc"], inst["bc"], inst["oracle"], B, rng,
                        pop=pop, gens=gens, **cfg)
    else:
        S, obj = run_aco(inst["eu"], inst["ev"], inst["cc"], inst["bc"], inst["oracle"], B, rng,
                         ants=pop, iters=gens, **cfg)
    return S, obj, (time.perf_counter() - t0) * 1000.0


def _load(name):
    meta, triples, preds = load(name)
    set_calib(name, fit_calib(preds))
    return meta, triples, preds


def chosen_of(inst, S):
    return [(inst["eu"][j], inst["ev"][j], float(inst["cc"][j])) for j in S]


def job(args):
    """One instance: LPDP + two metaheuristics (5 seeds) + 5x budget (seed 0) + restricted exact solution."""
    name, kind, tgt, extra = args
    meta, triples, preds = _load(name)
    inst = prepare(name, meta, triples, preds, tgt, kind)
    conf_of = {(c[0], c[1]): c[2] for c in inst["cand"]}

    t0 = time.perf_counter()
    plan, edges, cmp_edges, ok, mk, Mstar = plan_with(inst, tgt)
    t_plan = (time.perf_counter() - t0) * 1000.0
    R, n_obs, n_cmp, n_ok = metrics(inst, triples, edges)
    obj_lpdp = sum(conf_of[e] for e in cmp_edges)
    conf_ilp = ilp_objective(inst, tgt, Mstar)
    base = dict(graph=name, kind=kind, target=tgt, conf_ilp=("" if conf_ilp is None else round(conf_ilp, 6)))

    def row(method, seed, budget, obj, obj_s, R, n_cmp, n_ok, mk, t_s, t_p):
        return dict(base, budget=budget, method=method, seed=seed, obj=round(obj, 6),
                    obj_search=round(obj_s, 6), R=round(R, 4),
                    hit=(round(n_ok / n_cmp, 4) if n_cmp else ""), mk=mk, n_cmp=n_cmp,
                    t_search_ms=round(t_s, 2), t_plan_ms=round(t_p, 3))

    rows = [row("LPDP", 0, 0, obj_lpdp, obj_lpdp, R, n_cmp, n_ok, mk, 0.0, t_plan)]
    for method in ("ga", "aco"):
        for seed in range(SEEDS):
            S, obj_s, t_s = search(method, inst, seed)
            t0 = time.perf_counter()
            plan, edges, cmp_edges, ok, mk, Mstar = plan_with(inst, tgt, chosen_of(inst, S))
            R, n_obs, n_cmp, n_ok = metrics(inst, triples, edges)
            rows.append(row(method.upper(), seed, POP * GENS, sum(conf_of[e] for e in cmp_edges),
                            obj_s, R, n_cmp, n_ok, mk, t_s, (time.perf_counter() - t0) * 1000.0))
        if extra.get("x5"):
            S, obj_s, t_s = search(method, inst, 0, gens=GENS * 5)
            plan, edges, cmp_edges, ok, mk, Mstar = plan_with(inst, tgt, chosen_of(inst, S))
            R, n_obs, n_cmp, n_ok = metrics(inst, triples, edges)
            rows.append(row(method.upper(), 0, POP * GENS * 5, sum(conf_of[e] for e in cmp_edges),
                            obj_s, R, n_cmp, n_ok, mk, t_s, 0.0))
    return rows


def jobs_for(m=30):
    out = []
    for name, kind in GRAPHS:
        _, triples, _ = _load(name)
        for tgt in sample_targets(triples, kind, m):
            out.append((name, kind, tgt, {"x5": True}))
    return out


def _write(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ---------------- Sub-commands ----------------

def plan_feasible(P2, plan, k, cover=False):
    """Feasibility criterion independent of the planner's internal implementation.
    Chain type: at most k nodes per semester; every prerequisite edge inside the plan respects the prerequisite
    order, except edges on cycles (removed by the planner by Proposition 4; these are legitimate violations).
    Cover type: requirement edges have no precedence; only the per-semester capacity is checked."""
    by = defaultdict(int)
    for v, s in plan.items():
        by[s] += 1
    if any(c > k for c in by.values()):
        return False
    if cover:
        return True
    E = {(u, v) for (u, v) in P2 if u in plan and v in plan}
    succ = defaultdict(set)
    for u, v in E:
        succ[u].add(v)
    for (u, v) in E:
        if plan[u] < plan[v]:
            continue
        seen, dq = {v}, deque([v])        # a violating edge must lie on a cycle: v reaches u
        while dq and u not in seen:
            for w in succ.get(dq.popleft(), ()):
                if w not in seen:
                    seen.add(w)
                    dq.append(w)
        if u not in seen:
            return False
    return True


def cmd_sanity():
    """(1) The bitmap acyclicity test agrees with would_cycle edge by edge; (2) greedy decoding reproduces the
    LPDP selection; (3) the chosen parameter does not change the LPDP result; (4) the plans of LPDP and of the
    metaheuristics pass the independent feasibility criterion."""
    cnt = defaultdict(int)
    tot = defaultdict(int)
    for name, kind in GRAPHS:
        meta, triples, preds = _load(name)
        for tgt in sample_targets(triples, kind, 6):
            inst = prepare(name, meta, triples, preds, tgt, kind)
            m = len(inst["cc"])
            # (1) add the edges one by one in a random order and compare the two acyclicity tests
            order = list(range(m))
            random.Random(1).shuffle(order)
            Pw, Se = dict(inst["P"]), []
            for j in order[: min(m, 300)]:
                a = inst["oracle"].creates_cycle(inst["eu"][j], inst["ev"][j], Se)
                if kind == "chain":
                    tot["1 cycle test"] += 1
                    cnt["1 cycle test"] += int(a != would_cycle(Pw, inst["eu"][j], inst["ev"][j]))
                if not a:
                    Pw[(inst["eu"][j], inst["ev"][j])] = 1.0
                    Se.append((inst["eu"][j], inst["ev"][j]))
            # (2) greedy decoding in descending order of confidence == the internal selection of LPDP
            S = greedy_decode(range(m), inst["eu"], inst["ev"], inst["bc"], inst["oracle"], B)
            mine = sorted((inst["eu"][j], inst["ev"][j]) for j in S)
            if kind == "chain":
                needed, _, _ = horizon_closure_obs(inst["P"], inst["Q"], tgt, D)
                lp = select_candidates([c for c in inst["cand"] if c[1] in needed], inst["P"], B,
                                       "calib", random.Random(0))
            else:
                lp = [(u, v, cc) for u, v, cc, cr in
                      sorted(inst["cand"], key=lambda x: (-x[2], -x[3]))[:B]]
            tot["2 greedy reproduces selection"] += 1
            cnt["2 greedy reproduces selection"] += int(sorted((u, v) for u, v, _ in lp) != mine)
            # (3) the chosen channel and the native LPDP procedure give the same result
            p0 = plan_with(inst, tgt)
            p1 = plan_with(inst, tgt, lp)
            tot["3 chosen channel"] += 1
            cnt["3 chosen channel"] += int((p0[0], sorted(p0[1]), p0[4]) != (p1[0], sorted(p1[1]), p1[4]))
            # (4) independent feasibility criterion: the plan of LPDP itself + the plans of the metaheuristics
            tot["4 plans feasible"] += 1
            cnt["4 plans feasible"] += int(not plan_feasible(inst["P"], p0[0], K, kind == "cover") or not p0[3])
            for method in ("ga", "aco"):
                Sx, _, _ = search(method, inst, 0, gens=5, pop=6)
                ch = chosen_of(inst, Sx)
                plan, edges, cmp_edges, ok, mk, Mstar = plan_with(inst, tgt, ch)
                P2 = dict(inst["P"])
                P2.update({(u, v): c for u, v, c in ch})
                tot["4 plans feasible"] += 1
                cnt["4 plans feasible"] += int(not plan_feasible(P2, plan, K, kind == "cover") or not ok)
        print(f"  {name:<14} " + "  ".join(f"{k}={cnt[k]}/{tot[k]}" for k in
              ("1 cycle test", "2 greedy reproduces selection", "3 chosen channel", "4 plans feasible")), flush=True)
    bad = sum(cnt.values())
    print("Mismatches =", bad, " (0 means passed)")
    return bad


def _tune_job(args):
    name, kind, tgt, grid = args
    meta, triples, preds = _load(name)
    inst = prepare(name, meta, triples, preds, tgt, kind)
    lp_obj = float(inst["cc"][greedy_decode(range(len(inst["cc"])), inst["eu"], inst["ev"],
                                            inst["bc"], inst["oracle"], B)].sum())
    rows = []
    for method in ("ga", "aco"):
        for ci, cfg in enumerate(grid[method]):
            for seed in range(3):
                _, obj, _ = search(method, inst, seed, cfg=cfg)
                # an empty candidate pool (both objective values are 0) counts as a tie, not as 0
                ratio = 1.0 if lp_obj == 0 else obj / lp_obj
                rows.append(dict(graph=name, method=method.upper(), cfg=ci, seed=seed,
                                 ratio=round(ratio, 6)))
    return rows


def cmd_tune(nproc=40):
    """Grid tuning on sample instances: the configuration is chosen by the mean relative objective (objective / LPDP objective), which favours the baseline."""
    import json
    grid = {"ga": [dict(pm=pm, tourn=t) for pm in (0.1, 0.2, 0.4) for t in (2, 3)],
            "aco": [dict(alpha=1.0, beta=b, rho=r) for b in (1.0, 2.0, 5.0) for r in (0.1, 0.3)]}
    names = {"edu_dm", "edu_course", "edu_course_tc", "onet_job"}
    jobs = [(name, kind, tgt, grid) for name, kind in GRAPHS if name in names
            for tgt in sample_targets(_load(name)[1], kind, 8)]
    rows = []
    from multiprocessing import Pool
    with Pool(nproc) as pool:
        for r in pool.imap_unordered(_tune_job, jobs):
            rows.extend(r)
    _write(rows, TAB / "metaheuristic_tuning.csv")
    agg = defaultdict(list)
    for r in rows:
        agg[(r["method"], r["cfg"])].append(r["ratio"])
    best = {}
    for method in ("ga", "aco"):
        print(method.upper())
        for ci, cfg in enumerate(grid[method]):
            v = agg[(method.upper(), ci)]
            print(f"  cfg#{ci} {cfg}  mean relative objective={np.mean(v):.4f}  worst={np.min(v):.4f}")
        means = [float(np.mean(agg[(method.upper(), c)])) for c in range(len(grid[method]))]
        tied = [c for c, m in enumerate(means) if m >= max(means) - 1e-9]          # configurations tied for the best value
        pref = [c for c in tied if grid[method][c] == PREFERRED[method]]
        best[method] = grid[method][(pref or tied)[0]]
    print("Selected configuration:", best)
    json.dump(best, open(CFG_FILE, "w"))
    return best


def cmd_main(nproc=40):
    import json
    if CFG_FILE.exists():
        CFG.update(json.load(open(CFG_FILE)))
    print("Configuration:", CFG, flush=True)
    rows = []
    from multiprocessing import Pool
    jobs = jobs_for()
    with Pool(nproc) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs)):
            rows.extend(r)
            if (i + 1) % 30 == 0:
                print(f"  progress {i + 1}/{len(jobs)}", flush=True)
    _write(rows, TAB / "metaheuristic_detail.csv")
    summarize(rows)


def _time_job(args):
    """Timing of one instance (total time = selection search + the same planner run with the selected edges), seed 0. Module-level so that it can be dispatched to worker processes."""
    name, kind, tgt, _ = args
    meta, triples, preds = _load(name)
    inst = prepare(name, meta, triples, preds, tgt, kind)
    out = []
    t0 = time.perf_counter()
    plan_with(inst, tgt)
    out.append(dict(graph=name, target=tgt, method="LPDP", ms=(time.perf_counter() - t0) * 1000.0))
    for method in ("ga", "aco"):
        t0 = time.perf_counter()
        S, _, _ = search(method, inst, 0)
        plan_with(inst, tgt, chosen_of(inst, S))
        out.append(dict(graph=name, target=tgt, method=method.upper(),
                        ms=(time.perf_counter() - t0) * 1000.0))
    return out


def cmd_time(nproc=8):
    """Timing channel: LPDP / GA / ACO once each (seed 0), with fewer processes to limit the effect of contention on the timings."""
    import json
    if CFG_FILE.exists():
        CFG.update(json.load(open(CFG_FILE)))
    rows = []
    from multiprocessing import Pool
    with Pool(nproc) as pool:
        for r in pool.imap_unordered(_time_job, jobs_for()):
            rows.extend(r)
    _write([dict(r, ms=round(r["ms"], 3)) for r in rows], TAB / "metaheuristic_timing.csv")
    print("Graph            n      LPDP/ms     GA/ms    ACO/ms    GA/LPDP  ACO/LPDP")
    for g, _ in GRAPHS:
        m = {mth: np.mean([r["ms"] for r in rows if r["graph"] == g and r["method"] == mth])
             for mth in ("LPDP", "GA", "ACO")}
        print(f"{g:<15} {sum(1 for r in rows if r['graph'] == g and r['method'] == 'LPDP'):>3}  "
              f"{m['LPDP']:>9.3f}  {m['GA']:>8.1f}  {m['ACO']:>8.1f}   {m['GA'] / m['LPDP']:>6.0f}x  {m['ACO'] / m['LPDP']:>6.0f}x")


def _num(rows):
    out = []
    for r in rows:
        r = dict(r)
        for k in ("obj", "obj_search", "R", "mk", "n_cmp", "seed", "budget", "t_search_ms", "t_plan_ms"):
            r[k] = float(r[k])
        r["hit"] = float(r["hit"]) if r["hit"] not in ("", None) else float("nan")
        r["conf_ilp"] = float(r["conf_ilp"]) if r["conf_ilp"] not in ("", None) else None
        out.append(r)
    return out


def summarize(rows=None):
    if rows is None:
        rows = list(csv.DictReader(open(TAB / "metaheuristic_detail.csv")))
    rows = _num(rows)
    lp = {(r["graph"], r["target"]): r for r in rows if r["budget"] == 0}
    main = [r for r in rows if r["budget"] == POP * GENS]
    x5 = [r for r in rows if r["budget"] == POP * GENS * 5]
    out = []
    f = lambda x: "   -  " if x == "" else f"{x:.3f}"
    print("\nGraph           Method  Objective  (seed std)  Reliab.  Hit     Semest.  Time/ms   Equal  Better  Worse")
    for g, _ in GRAPHS:
        tg = [t for (gg, t) in lp if gg == g]
        for mth in ("LPDP", "GA", "ACO"):
            rs = [lp[(g, t)] for t in tg] if mth == "LPDP" else [r for r in main if r["graph"] == g and r["method"] == mth]
            t = np.mean([r["t_search_ms"] + r["t_plan_ms"] for r in rs])
            eq = bt = ws = ""
            if mth != "LPDP":
                d = [r["obj"] - lp[(g, r["target"])]["obj"] for r in rs]
                eq, bt, ws = (np.mean(np.array(d) >= -1e-6), np.mean(np.array(d) > 1e-6),
                              np.mean(np.array(d) < -1e-6))
            hit = [r["hit"] for r in rs if r["hit"] == r["hit"]]
            out.append(dict(graph=g, method=mth, runs=len(rs), instances=len(tg),
                            obj=round(float(np.mean([r["obj"] for r in rs])), 4),
                            obj_std=round(float(np.std([r["obj"] for r in rs])), 4),
                            R=round(float(np.mean([r["R"] for r in rs])), 3),
                            hit=round(float(np.mean(hit)), 3) if hit else "",
                            hit_std=round(float(np.std(hit)), 3) if hit else "",
                            mk=round(float(np.mean([r["mk"] for r in rs])), 2),
                            ms=round(float(t), 2),
                            eq="" if eq == "" else round(float(eq), 3),
                            better="" if bt == "" else round(float(bt), 3),
                            worse="" if ws == "" else round(float(ws), 3)))
            print(f"{g:<15} {mth:<4} {out[-1]['obj']:>8.4f}  ({out[-1]['obj_std']:.4f})   "
                  f"{out[-1]['R']:>7.3f}  {f(out[-1]['hit']):>6}  {out[-1]['mk']:>6.2f}  "
                  f"{out[-1]['ms']:>9.2f}  {f(eq):>5} {f(bt):>5} {f(ws):>5}")
    _write(out, TAB / "metaheuristic_summary.csv")

    print("\n[Convergence check at 5x budget] 50 000 solution constructions (seed 0) versus 10 000:")
    for mth in ("GA", "ACO"):
        a = {(r["graph"], r["target"]): r for r in main if r["method"] == mth and r["seed"] == 0}
        b = {(r["graph"], r["target"]): r for r in x5 if r["method"] == mth}
        imp = [b[k]["obj"] - a[k]["obj"] for k in b if k in a]
        print(f"  {mth}: instances with an improved objective {sum(x > 1e-6 for x in imp)}/{len(imp)}"
              f"; mean change {np.mean(imp):+.6f}")

    key = {k: r["conf_ilp"] for k, r in lp.items() if r["conf_ilp"] is not None and r["n_cmp"] > 0}
    print(f"\n[Restricted exact solution, ILP] comparable instances: {len(key)}")
    for mth in ("LPDP", "GA", "ACO"):
        src = list(lp.values()) if mth == "LPDP" else main
        gaps = [(key[(r["graph"], r["target"])] - r["obj"]) / key[(r["graph"], r["target"])]
                for r in src if r["method"] == mth and (r["graph"], r["target"]) in key]
        print(f"  {mth:<4} share of runs reaching the exact optimum: {(np.array(gaps) <= 1e-6).mean():.3f}"
              f"; mean optimality gap {np.mean(gaps) * 100:.2f}%; max gap {np.max(gaps) * 100:.2f}%")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "sanity"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if cmd == "sanity":
        sys.exit(1 if cmd_sanity() else 0)
    elif cmd == "tune":
        cmd_tune(n or 40)
    elif cmd == "main":
        cmd_main(n or 40)
    elif cmd == "time":
        cmd_time(n or 8)
    else:
        summarize()
