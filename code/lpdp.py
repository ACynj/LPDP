#!/usr/bin/env python3
"""LPDP v2: confidence-aware dynamic programming for learning path planning (horizon + risk budget protocol).

Problem (LPDP)
  Input: a learning dependency graph G=(V, P union Q), where P holds prerequisite edges (observed edges have c=1,
  completed candidate edges have c in (0,1)) and Q holds requirement edges; a goal node g; a path horizon D
  (the plan covers g and its prerequisites within D hops); a risk budget B (at most B completed edges are
  introduced); a per-semester capacity K; a semester budget T.
  Plan: a semester assignment that covers the observed skeleton (the D-hop closure over observed prerequisite
  edges) plus at most B completed edges (selected by confidence), satisfies prerequisite consistency and the
  capacity constraint. Objective: maximize the path reliability R (the fraction of plan edges that pass
  verification), then minimize the makespan.

Algorithm
  1) Skeleton: D-hop closure over the observed P edges;
  2) Completion candidates: for each completion query (v, r, ?) of a skeleton node v, take the top-5 candidate
     edges (u->v, conf);
  3) Selection and layered packing: select at most B candidates by confidence (acyclicity filter), then Kahn
     layering + per-layer capacity packing (optimal makespan, Proposition 2);
  4) Failure recovery: delete the edges that fail verification -> refill the budget -> reschedule with the
     executed semesters frozen (Proposition 5);
  5) Incremental replanning: when new edges arrive -> reschedule only the affected nodes and freeze the other
     semesters (deviation bound, Proposition 6)."""
from __future__ import annotations

import json
import os
import random
import heapq
import time
from collections import defaultdict, deque
from pathlib import Path

# Directories can be redirected with environment variables, e.g. for the low-resource split or for the
# predictions of another completion model:
#   LPDP_PROC   processed data directory (graphs_meta.json, splits/);  default data/processed
#   LPDP_PREDS  directory of the completion predictions;               default <LPDP_PROC>/preds
ROOT = Path(__file__).resolve().parent.parent
PROC = Path(os.environ.get("LPDP_PROC") or ROOT / "data/processed")
PREDS = Path(os.environ.get("LPDP_PREDS") or PROC / "preds")

CHAIN_RELS = {"requiresConcept", "requiresCourse"}
COVER_RELS = {"requiresSkill", "requiresKnowledge", "requiresAbility",
              "requiresEssentialSkill", "requiresEssentialKnowledge"}
# The relations whose completed edges can enter a plan (prerequisite relations of the chain-type graphs,
# requirement relations of the cover-type graphs). The calibrator is fitted on these relations only.
PLANNING_RELS = CHAIN_RELS | COVER_RELS

# ---------------- Confidence calibration (rank-bucket empirical hit rate, estimated on validation queries) ----------------

CALIB = {}  # graph name -> [p1, .., p_topk] (empirical hit rate of each candidate rank on the validation set)
CALIB_FN = None  # optional hook CALIB_FN(graph, rank, candidate) -> (calibrated confidence, raw confidence)
                 # (used by 16_calibration_methods.py to plan with another calibrator)


def fit_calib(preds, topk=None, rels=PLANNING_RELS):
    """Rank-bucket calibration: conf(rank=k) = hit rate of the candidate at rank k among the validation queries
    of the planning relations (the relations whose completed edges can enter a plan; `rels` narrows or widens the
    set). `topk` defaults to the number of candidates per query stored with the predictions (5 in the main
    experiment; larger candidate pools are produced with 05_kgc.py --topk). Returns a list."""
    if topk is None:
        topk = int(preds.get("topk", 5))
    hits = [0] * topk
    cnt = [0] * topk
    for q in preds["queries"]:
        if q["split"] != "valid" or q["r"] not in rels:
            continue
        for k, c in enumerate(q["cands"][:topk]):
            cnt[k] += 1
            hits[k] += c["hit"]
    # Laplace smoothing; the values only serve as a sort key, so monotonicity is not enforced
    p = [(hits[k] + 1.0) / (cnt[k] + 2.0) if cnt[k] else 0.5 for k in range(topk)]
    return p


def set_calib(name, p):
    CALIB[name] = p


def _conf_of(name, rank, c):
    """Return (calibrated confidence, raw softmax confidence)."""
    if CALIB_FN is not None:
        return CALIB_FN(name, rank, c)
    if name in CALIB:
        p = CALIB[name]
        if rank < len(p):
            return p[rank], c["conf"]
    return c["conf"], c["conf"]


def would_cycle(P, u, v):
    """Would adding edge u->v create a cycle (equivalently, is u reachable from v along P)? BFS, O(|E|)."""
    succ = defaultdict(set)
    for a, b in P:
        succ[a].add(b)
    seen = {v}
    dq = deque([v])
    while dq:
        x = dq.popleft()
        if x == u:
            return True
        for w in succ.get(x, ()):
            if w not in seen:
                seen.add(w)
                dq.append(w)
    return False


def _scc_nontrivial(succ):
    """Iterative Tarjan: return {node: component root} for the nodes of non-trivial strongly connected components (on real cycles) only."""
    index, low, onstk = {}, {}, set()
    stack, out, counter = [], {}, [0]
    for root in list(succ):
        if root in index:
            continue
        index[root] = low[root] = counter[0]
        counter[0] += 1
        stack.append(root)
        onstk.add(root)
        work = [(root, iter(succ[root]))]
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter[0]
                    counter[0] += 1
                    stack.append(w)
                    onstk.add(w)
                    work.append((w, iter(succ.get(w, ()))))
                    advanced = True
                    break
                if w in onstk and index[w] < low[v]:
                    low[v] = index[w]
            if advanced:
                continue
            work.pop()
            if work and low[v] < low[work[-1][0]]:
                low[work[-1][0]] = low[v]
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    onstk.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                if len(comp) > 1:
                    for w in comp:
                        out[w] = v
    return out


def break_cycles(P2, needed):
    """Remove cycle edges (noise handling): only edges on real cycles are deleted. Non-trivial strongly connected
    components are computed repeatedly; each time, the largest in-edge inside the component of the
    lexicographically largest node on the cycle is deleted (that edge is necessarily on the cycle), so the
    legitimate prerequisite edges of the nodes downstream of the cycle are untouched. Returns the list of deleted edges."""
    removed = []
    succ, pred = defaultdict(list), defaultdict(list)
    for (u, v) in P2:
        if u in needed and v in needed:
            succ[u].append(v)
            pred[v].append(u)
    while True:
        comp = _scc_nontrivial(succ)
        if not comp:
            break
        v = max(comp)
        cands = sorted(u for u in pred[v] if comp.get(u) == comp[v])
        if not cands:
            break
        u = cands[-1]
        P2.pop((u, v), None)
        succ[u].remove(v)
        pred[v].remove(u)
        removed.append((u, v))
    return removed


# ---------------- Data loading ----------------

def load(name):
    meta = json.load(open(PROC / "graphs_meta.json"))[name]
    triples = {"train": [], "valid": [], "test": []}
    for split in triples:
        with open(PROC / f"splits/{name}/{split}.tsv") as f:
            for line in f:
                h, r, t = line.rstrip("\n").split("\t")
                triples[split].append((h, r, t))
    preds = json.load(open(PREDS / f"{name}.json"))
    return meta, triples, preds


def _qmap(preds, rels):
    qmap = {}
    for q in preds["queries"]:
        if q["r"] in rels:
            qmap.setdefault((q["h"], q["r"]), []).append(q)
    return qmap


def build_chain_instance(name, meta, triples, preds, target):
    """P: observed prerequisite edges (prereq->target, c=1) + the completion candidate pool (top-5 per query, with
    two confidences); Q: observed requirement edges of the target. A candidate is (u, v, conf_calib, conf_raw)."""
    P, P_obs = {}, set()
    for h, r, t in triples["train"]:
        if r in CHAIN_RELS:
            P[(t, h)] = 1.0
            P_obs.add((t, h))
    cand = []
    for q in preds["queries"]:
        if q["r"] not in CHAIN_RELS:
            continue
        for k, c in enumerate(q["cands"]):
            if (c["t"], q["h"]) in P:
                continue
            cc, cr = _conf_of(name, k, c)
            cand.append((c["t"], q["h"], cc, cr))
    # deduplicate by (u, v), keeping the highest calibrated confidence
    best = {}
    for u, v, cc, cr in cand:
        if (u, v) not in best or cc > best[(u, v)][0]:
            best[(u, v)] = (cc, cr)
    cand = [(u, v, cc, cr) for (u, v), (cc, cr) in best.items()]
    Q = {}
    for h, r, t in triples["train"]:
        if h == target and r in CHAIN_RELS:
            Q[(h, t)] = 1.0
    pool = set(triples["train"] + triples["valid"] + triples["test"])
    return P, P_obs, Q, cand, pool


def build_cover_instance(name, meta, triples, preds, target):
    """Cover type: Q = observed requirement edges of the target; candidates = predicted requirement edges (top-5, two confidences)."""
    Q = {}
    for h, r, t in triples["train"]:
        if h == target and r in COVER_RELS:
            Q[(h, t)] = 1.0
    cand = []
    for q in preds["queries"]:
        if q["h"] != target or q["r"] not in COVER_RELS:
            continue
        for k, c in enumerate(q["cands"]):
            if (q["h"], c["t"]) in Q:
                continue
            cc, cr = _conf_of(name, k, c)
            cand.append((q["h"], c["t"], cc, cr))
    best = {}
    for u, v, cc, cr in cand:
        if (u, v) not in best or cc > best[(u, v)][0]:
            best[(u, v)] = (cc, cr)
    cand = [(u, v, cc, cr) for (u, v), (cc, cr) in best.items()]
    pool = set(triples["train"] + triples["valid"] + triples["test"])
    return {}, set(), Q, cand, pool


# ---------------- Graph operations ----------------

def succ_pred(P):
    succ, pred = defaultdict(set), defaultdict(set)
    for u, v in P:
        succ[u].add(v)
        pred[v].add(u)
    return succ, pred


def horizon_closure_obs(P, Q, target, D):
    """D-hop closure over the observed P edges (including the target and the Q elements)."""
    succ, pred = succ_pred(P)
    needed = {target}
    for (g, r) in Q:
        if g == target:
            needed.add(r)
    frontier = set(needed)
    for _ in range(D - 1):
        nxt = set()
        for v in frontier:
            for u in pred.get(v, ()):
                if u not in needed:
                    nxt.add(u)
        if not nxt:
            break
        needed |= nxt
        frontier = nxt
    return needed, succ, pred


def layering(P, needed):
    pred, succ = defaultdict(set), defaultdict(set)
    nodes = set(needed)
    for u, v in P:
        if u in needed and v in needed:
            pred[v].add(u)
            succ[u].add(v)
    indeg = {n: len(pred.get(n, ())) for n in nodes}
    dq = deque([n for n in nodes if indeg[n] == 0])
    lvl = {}
    while dq:
        u = dq.popleft()
        for v in succ.get(u, ()):
            indeg[v] -= 1
            lvl[v] = max(lvl.get(v, 0), lvl.get(u, 0) + 1)
            if indeg[v] == 0:
                dq.append(v)
    cycles = [n for n in nodes if indeg.get(n, 0) > 0]
    for n in nodes:
        lvl.setdefault(n, 0)
    return lvl, succ, pred, cycles



def _prune_to_target(P2, needed, target):
    """Plan graph after cycle removal, restricted to the nodes from which the target is still reachable.
    A node whose every path to the target led through a removed cycle edge is no longer needed for the goal and
    is dropped from the plan. Returns (needed, lvl, succ, pred) in the same form as layering()."""
    lvl, succ, pred, _ = layering(P2, needed)
    if target not in needed:
        return set(needed), lvl, succ, pred
    anc, stack = {target}, [target]
    while stack:
        v = stack.pop()
        for u in pred.get(v, ()):
            if u not in anc:
                anc.add(u)
                stack.append(u)
    if anc == set(needed):
        return set(needed), lvl, succ, pred
    lvl = {v: lvl[v] for v in anc}
    succ = defaultdict(set, {v: succ[v] & anc for v in anc})
    pred = defaultdict(set, {v: pred[v] & anc for v in anc})
    return anc, lvl, succ, pred

def min_makespan(P, needed, K):
    """Optimal makespan of layered packing: M* = sum over levels l of ceil(w_l / K)."""
    lvl, _, _, _ = layering(P, needed)
    width = defaultdict(int)
    for v in needed:
        width[lvl[v]] += 1
    M = 0
    for l in sorted(width):
        M += -(-width[l] // K)
    return M, lvl


# ---------------- Plan generation ----------------

def select_candidates(cand, P, B, mode, rng):
    """Select at most B completed edges from the candidates without introducing a cycle.
    mode: "calib" = descending calibrated confidence; "raw" = descending softmax confidence; "random" = random order.
    Returns (u, v, conf_calib)."""
    if mode == "random":
        rng.shuffle(cand)
    elif mode == "raw":
        cand = sorted(cand, key=lambda x: -x[3])
    else:
        cand = sorted(cand, key=lambda x: (-x[2], -x[3]))
    out = []
    Pw = dict(P)
    for u, v, cc, cr in cand:
        if len(out) >= B:
            break
        if (u, v) in Pw:
            continue
        if would_cycle(Pw, u, v):
            continue
        Pw[(u, v)] = cc
        out.append((u, v, cc))
    return out


def _plan_nodes(P, P_obs, Q, target, D, sources=()):
    """The full node set of the plan: the target with its D-hop closure, the requirement elements and the given
    source nodes (prerequisite ends of completed edges), followed by the transitive predecessor closure over
    observed prerequisite edges. Shared by plan_chain and incremental_replan so that both cover the same node set.
    Returns (needed, succ, pred)."""
    needed, succ, pred = horizon_closure_obs(P, Q, target, D)
    for u in sources:
        needed.add(u)
    for (u, v) in P:                 # completed edges merged into the graph (not observed): their prerequisite end is a plan node too
        if v in needed and (u, v) not in P_obs:
            needed.add(u)
    changed = True
    while changed:
        changed = False
        for v in list(needed):
            for u in pred.get(v, ()):
                if (u, v) in P_obs and u not in needed:
                    needed.add(u)
                    changed = True
    return needed, succ, pred


def plan_chain(P, P_obs, Q, cand, target, D, B, K, T=None, mode="calib", seed=0, stats=None,
               chosen=None, state=None):
    """Plan for a chain-type graph. T=None uses the loose budget len(needed)+2.
    Returns (plan, edges, cmp_edges, ok, makespan, Mstar); stats records the number of removed cycle edges.
    When chosen is given, the internal selection is skipped and the given completed edges [(u, v, conf)] are used
    (for baseline comparisons).
    When state is a dict, it receives the node set, the cycle-free graph and the levels of this planning call
    (used as the old state by incremental replanning)."""
    rng = random.Random(seed)
    needed, succ, pred = horizon_closure_obs(P, Q, target, D)
    if chosen is None:
        chosen = select_candidates([c for c in cand if c[1] in needed], P, B, mode, rng)
    P2 = dict(P)
    for u, v, c in chosen:
        P2[(u, v)] = c
    needed, succ, pred = _plan_nodes(P, P_obs, Q, target, D, [u for u, v, c in chosen])
    removed = break_cycles(P2, needed)
    if stats is not None:
        stats["cycle_edges"] = len(removed)
    needed, lvl, succ2, pred2 = _prune_to_target(P2, needed, target)
    # M* = sum over levels of ceil(w_l/K): levels are already computed, so count the layer widths directly (same result as min_makespan, without a second layering)
    width = defaultdict(int)
    for v in needed:
        width[lvl[v]] += 1
    Mstar = sum(-(-w // K) for w in width.values())
    if T is None:
        T = len(needed) + 2
    # the second and third terms of the sort key (minimum in-edge confidence, unlock count) depend only on (P2, needed); compute them once
    minconf = {v: 1.0 for v in needed}
    for (u, v), c in P2.items():
        if u in needed and v in needed and c < minconf[v]:
            minconf[v] = c
    unlock = {v: sum(1 for w in succ2.get(v, ()) if w in needed) for v in needed}

    def _key(v):
        return (lvl[v], -minconf[v], -unlock[v], v)

    # Critical-path priority: bot[v] is the length of the longest chain of successors of v inside the plan.
    bot = {}
    for v in sorted(needed, key=lambda x: (-lvl[x], x)):          # decreasing level = reverse topological order
        bot[v] = max((bot[w] + 1 for w in succ2.get(v, ()) if w in needed), default=0)

    def _key_cp(v):
        return (-bot[v], lvl[v], -minconf[v], -unlock[v], v)

    # Semester-by-semester scheduling: the ready set holds the nodes whose prerequisites are all placed in earlier
    # semesters; the first K nodes by (level, observed first, confidence descending, unlock count) are taken.
    # The ready set is maintained through the count of unscheduled prerequisites, O((|V|+|E|) log|V|), which is
    # equivalent to scanning all unscheduled nodes every semester but avoids the O(|V|^2/K) repeated scans.
    def _schedule(key):
        plan = {}
        pend = {v: len(pred2.get(v, ())) for v in needed}
        ready = sorted((v for v in needed if pend[v] == 0), key=key)
        for s in range(1, T + 1):
            if target in plan:
                break
            if not ready:
                break
            take, ready = ready[:K], ready[K:]
            for v in take:
                plan[v] = s
            newly = []
            for v in take:
                for w in succ2.get(v, ()):
                    pend[w] -= 1
                    if pend[w] == 0:
                        newly.append(w)
            if newly:
                ready = sorted(ready + newly, key=key)
        return plan

    # Two list schedules of the same graph: level first (the one bounded by M*, Proposition 2) and critical path
    # first (shorter when the levels are wide); the shorter schedule is kept, so the bound still holds.
    plan = _schedule(_key)
    plan_cp = _schedule(_key_cp)
    if plan_cp and (not plan or max(plan_cp.values()) < max(plan.values())):
        plan = plan_cp
    edges = [(u, v) for (u, v), c in P2.items()
             if u in plan and v in plan and plan[u] < plan[v]]
    cmp_edges = [e for e in edges if e not in P_obs]
    ok = target in plan
    makespan = max(plan.values()) if plan else 0
    if state is not None:
        state.update(needed=set(needed), P=P2, lvl=dict(lvl))
    return plan, edges, cmp_edges, ok, makespan, Mstar


def plan_cover(Q, cand, target, B, K, T=None, mode="calib", seed=0, chosen=None):
    """Cover-type plan. Returns (plan, edges, cmp_edges, ok, makespan, Mstar).
    When chosen is given, the internal selection is skipped and the given completed edges are used (for baselines)."""
    rng = random.Random(seed)
    if chosen is not None:
        pass
    elif mode == "random":
        rng.shuffle(cand)
    elif mode == "raw":
        cand = sorted(cand, key=lambda x: -x[3])
    else:
        cand = sorted(cand, key=lambda x: (-x[2], -x[3]))
    if chosen is None:
        chosen = [(u, v, cc) for u, v, cc, cr in cand[:B]]
    Q2 = dict(Q)
    for g, r, c in chosen:
        Q2[(g, r)] = c
    items = sorted([r for (g, r) in Q2 if g == target],
                   key=lambda r: -Q2[(target, r)])
    Mstar = -(-len(items) // K) + 1  # semesters for the elements + the semester of the target
    if T is None:
        T = len(items) + 2
    plan = {}
    s = 1
    for i in range(0, len(items), K):
        if s > T:
            break
        for r in items[i:i + K]:
            plan[r] = s
        s += 1
    plan[target] = min(s, T)
    edges = [(target, r) for r in plan if r != target]
    cmp_edges = [e for e in edges if e not in Q]
    ok = target in plan
    makespan = max(plan.values()) if plan else 0
    return plan, edges, cmp_edges, ok, makespan, Mstar


def random_plan_cover(Q, cand, target, B, K, T=None, seed=0):
    rng = random.Random(seed + 999)
    chosen = rng.sample(cand, min(B, len(cand))) if cand else []
    Q2 = dict(Q)
    for g, r, c in chosen:
        Q2[(g, r)] = c
    items = [r for (g, r) in Q2 if g == target]
    rng.shuffle(items)
    Mstar = -(-len(items) // K) + 1
    if T is None:
        T = len(items) + 2
    plan = {}
    s = 1
    for i in range(0, len(items), K):
        if s > T:
            break
        for r in items[i:i + K]:
            plan[r] = s
        s += 1
    plan[target] = min(s, T)
    edges = [(target, r) for r in plan if r != target]
    cmp_edges = [e for e in edges if e not in Q]
    ok = target in plan
    makespan = max(plan.values()) if plan else 0
    return plan, edges, cmp_edges, ok, makespan, Mstar


# ---------------- Verification and failure recovery ----------------

def _hit(u, v, true_pool, rels, cover):
    """Verify one completed edge. For the chain type, (u, v) means that u is a prerequisite of v and the truth is
    (v, r, u); for the cover (requirement) type, the truth of (g, r) is (g, r', r), which must be looked up in the
    requirement direction with cover=True."""
    if cover:
        return any((u, r, v) in true_pool for r in rels)
    return any((v, r, u) in true_pool for r in rels)


def verify_edges(edges, observed, true_pool, rels, cover=False):
    n_obs = n_cmp = n_cmp_ok = 0
    for (u, v) in edges:
        if (u, v) in observed:
            n_obs += 1
        else:
            n_cmp += 1
            if _hit(u, v, true_pool, rels, cover):
                n_cmp_ok += 1
    total = n_obs + n_cmp
    R = (n_obs + n_cmp_ok) / total if total else 1.0
    return R, n_obs, n_cmp, n_cmp_ok


def failed_of(cmp_edges, true_pool, rels, cover=False):
    return [e for e in cmp_edges if not _hit(e[0], e[1], true_pool, rels, cover)]


def _legacy_recover_chain(P, P_obs, Q, cand, target, D, B, K, T, plan, failed, seed=0):
    """[Legacy implementation, kept only to reproduce the recovery.csv files dated before 2026-12-17; the experiments
    use recover_chain below.] Delete the failed edges -> refill the budget -> reschedule with the executed
    semesters frozen. It deviates from the description in the paper in two ways: the refill step does not exclude
    the edges that failed verification from the candidate pool (failed edges with confidence >= 0.5 are selected
    again), and the prerequisite end of a refilled edge is scheduled after the frozen head node, so a refilled
    edge never enters the final plan."""
    P2 = dict(P)
    for u, v in failed:
        P2.pop((u, v), None)
    chosen_set = {(u, v) for (u, v), c in P2.items() if (u, v) not in P_obs}
    free = B - len(chosen_set)
    refill = []
    Pw = dict(P2)
    for u, v, cc, cr in sorted([c for c in cand if (c[0], c[1]) not in P2], key=lambda x: -x[2]):
        if len(refill) >= max(free, 0):
            break
        if cc < 0.5:
            continue
        if would_cycle(Pw, u, v):
            continue
        Pw[(u, v)] = cc
        refill.append((u, v, cc))
    for u, v, c in refill:
        P2[(u, v)] = c
    needed, succ2, pred2 = horizon_closure_obs(P2, Q, target, D)
    for u, v, c in refill:
        if u not in needed:
            needed.add(u)
    break_cycles(P2, needed)
    needed, lvl, succ3, pred3 = _prune_to_target(P2, needed, target)
    frozen = {v: plan[v] for v in plan if v in needed}
    cur_sem = max(frozen.values()) if frozen else 0
    plan2 = dict(frozen)
    for s in range(cur_sem + 1, T + 1):
        if target in plan2:
            break
        cands = [v for v in needed - set(plan2)
                 if all((u in plan2) or (u not in needed) for u in pred3.get(v, ()))]
        if not cands:
            break
        cands.sort(key=lambda v: (lvl[v],
                                  -(min([c for (u, w), c in P2.items() if w == v and u in needed] or [1.0])), v))
        for v in cands[:K]:
            plan2[v] = s
    edges = [(u, v) for (u, v), c in P2.items()
             if u in plan2 and v in plan2 and plan2[u] < plan2[v]]
    return P2, plan2, edges, target in plan2


def _legacy_recover_cover(Q, cand, target, B, K, T, plan, failed, seed=0):
    """[Legacy implementation, kept only to reproduce the recovery.csv files dated before 2026-12-17; the experiments
    use recover_cover below.] The refill step does not exclude the edges that failed verification from the
    candidate pool, so failed edges with confidence >= 0.5 are selected again unchanged."""
    rng = random.Random(seed)
    Q2 = dict(Q)
    for g, r in failed:
        Q2.pop((g, r), None)
    used = [r for (g, r) in Q2 if g == target and (g, r) not in Q]
    free = B - len(used)
    refill = sorted([c for c in cand if (c[0], c[1]) not in Q2 and c[2] >= 0.5], key=lambda x: -x[2])[:max(free, 0)]
    for g, r, cc, cr in refill:
        Q2[(g, r)] = cc
    items = sorted([r for (g, r) in Q2 if g == target], key=lambda r: -Q2[(target, r)])
    plan2 = {}
    s = 1
    for i in range(0, len(items), K):
        if s > T:
            break
        for r in items[i:i + K]:
            plan2[r] = s
        s += 1
    plan2[target] = min(s, T)
    edges = [(target, r) for r in plan2 if r != target]
    return Q2, plan2, edges, target in plan2


# ---------------- Failure recovery (revised 2026-12-17) ----------------
#
# Follows the description in the paper: delete the edges that failed verification -> exclude them permanently
# from the candidate pool -> refill from the remaining candidates -> reschedule.
# A refill accepts only candidates whose calibrated confidence is at least REFILL_MIN_CONF: once a failure has
# occurred, only edges that are more likely to be confirmed are added.

REFILL_MIN_CONF = 0.5


def _schedule_after_frozen(P2, nodes, frozen, K, T, target=None):
    """The frozen nodes ({node: semester} of the executed semesters) keep their semesters; the other nodes are
    scheduled semester by semester into the remaining slots with the second-stage sort key
    (level, -min in-edge confidence, -unlock count, id). With target, the nodes are restricted to those from which
    the target is reachable after cycle removal (as in plan_chain). Returns {node: semester}."""
    break_cycles(P2, nodes)
    if target is None:
        lvl, succ, pred, _ = layering(P2, nodes)
    else:
        nodes, lvl, succ, pred = _prune_to_target(P2, nodes, target)
    minconf = {v: 1.0 for v in nodes}
    for (u, v), c in P2.items():
        if u in nodes and v in nodes and c < minconf[v]:
            minconf[v] = c
    unlock = {v: sum(1 for w in succ.get(v, ()) if w in nodes) for v in nodes}
    bot = {}
    for v in sorted(nodes, key=lambda x: (-lvl[x], x)):          # critical-path priority (see plan_chain)
        bot[v] = max((bot[w] + 1 for w in succ.get(v, ()) if w in nodes), default=0)
    start = max(frozen.values(), default=0) + 1
    fr_pred = {v: [frozen[u] for u in pred.get(v, ()) if u in frozen] for v in nodes if v not in frozen}

    def _run(key):
        sem = dict(frozen)
        todo = set(nodes) - set(sem)
        pend = {v: len(pred.get(v, ())) - len(fr_pred[v]) for v in todo}
        ready_at = {v: max(start, 1 + max(fr_pred[v])) if fr_pred[v] else start for v in todo}
        heap = [(ready_at[v], v) for v in todo if pend[v] == 0]
        heapq.heapify(heap)
        ready = []
        for s in range(start, T + 1):
            if not todo:
                break
            while heap and heap[0][0] <= s:
                ready.append(heapq.heappop(heap)[1])
            ready.sort(key=key)
            take, ready = ready[:K], ready[K:]
            for v in take:
                sem[v] = s
                todo.discard(v)
                for w in succ.get(v, ()):
                    if w in pend:
                        pend[w] -= 1
                        if pend[w] == 0:
                            heapq.heappush(heap, (max(s + 1, ready_at[w]), w))
        return sem

    # as in plan_chain: the shorter of the level-first and the critical-path-first schedule
    sem_a = _run(lambda v: (lvl[v], -minconf[v], -unlock[v], v))
    sem_b = _run(lambda v: (-bot[v], lvl[v], -minconf[v], -unlock[v], v))
    return sem_b if sem_b and max(sem_b.values()) < max(sem_a.values()) else sem_a


def recover_chain(P, P_obs, Q, cand, target, D, B, K, T, cur, failed, bad, frozen=None,
                  min_conf=REFILL_MIN_CONF):
    """One round of failure recovery on a chain-type graph.
    cur     completed edges of the current plan [(u, v), ...];
    failed  completed edges that failed verification in this round [(u, v), ...];
    bad     all completed edges that have failed verification so far (a set; failed is merged into it here, and
            these edges are never selected again);
    frozen  nodes of the executed semesters {node: semester}; their semesters are kept; empty by default (the
            plan has not started).
    Procedure: delete the failed edges -> refill with at most B - |kept completed edges| candidates -> reschedule
    (when frozen is empty, the original planner is used).
    A refill candidate must satisfy all of the following: its head lies in the D-hop observed skeleton of the
    target; it is not in bad; it is neither an observed edge nor a kept edge; its head has not been executed yet;
    its calibrated confidence is at least min_conf; it creates no cycle. Candidates are taken in descending order
    of (calibrated confidence, raw score).
    Returns (plan, edges, cmp_edges, ok, makespan, kept, refill)."""
    fset = {tuple(e[:2]) for e in failed}
    bad |= fset
    conf = {(u, v): (cc, cr) for u, v, cc, cr in cand}
    kept = [tuple(e[:2]) for e in cur if tuple(e[:2]) not in fset]
    free = B - len(kept)
    skeleton, _, _ = horizon_closure_obs(P, Q, target, D)
    frozen = dict(frozen or {})
    base = dict(P)
    for e in kept:
        base[e] = conf.get(e, (0.0, 0.0))[0]
    pool = [c for c in cand if c[1] in skeleton and (c[0], c[1]) not in bad and (c[0], c[1]) not in base
            and c[1] not in frozen and c[2] >= min_conf]
    refill = []
    for u, v, cc, cr in sorted(pool, key=lambda x: (-x[2], -x[3])):
        if len(refill) >= max(free, 0):
            break
        if would_cycle(base, u, v):
            continue
        base[(u, v)] = cc
        refill.append((u, v, cc))
    chosen = [(e[0], e[1], conf.get(e, (0.0, 0.0))[0]) for e in kept] + refill
    if not frozen:
        plan, edges, cmp_edges, ok, mk, _ = plan_chain(P, P_obs, Q, cand, target, D, B, K, T=T, chosen=chosen)
        return plan, edges, cmp_edges, ok, mk, kept, refill
    P2 = dict(P)
    for u, v, c in chosen:
        P2[(u, v)] = c
    needed, _, _ = _plan_nodes(P, P_obs, Q, target, D, [u for u, v, c in chosen])
    sem = _schedule_after_frozen(P2, set(needed) | set(frozen), frozen, K, T, target=target)
    ok = target in sem
    plan = {v: s for v, s in sem.items() if s <= sem[target]} if ok else dict(sem)
    edges = [(u, v) for (u, v) in P2 if u in plan and v in plan and plan[u] < plan[v]]
    return plan, edges, [e for e in edges if e not in P_obs], ok, (max(plan.values()) if plan else 0), kept, refill


def recover_cover(Q, cand, target, B, K, T, cur, failed, bad, min_conf=REFILL_MIN_CONF):
    """One round of failure recovery on a cover-type graph: delete the failed edges -> refill (edges that have never
    failed, not among the observed requirement edges or the kept edges, calibrated confidence at least min_conf,
    in descending order of (calibrated confidence, raw score)) -> sort and pack again.
    The parameters mean the same as in recover_chain. Returns (plan, edges, cmp_edges, ok, makespan, kept, refill)."""
    fset = {tuple(e[:2]) for e in failed}
    bad |= fset
    conf = {(g, r): (cc, cr) for g, r, cc, cr in cand}
    kept = [tuple(e[:2]) for e in cur if tuple(e[:2]) not in fset]
    free = B - len(kept)
    pool = [c for c in cand if (c[0], c[1]) not in bad and (c[0], c[1]) not in Q
            and (c[0], c[1]) not in set(kept) and c[2] >= min_conf]
    pool.sort(key=lambda x: (-x[2], -x[3]))
    refill = [(g, r, cc) for g, r, cc, cr in pool[:max(free, 0)]]
    chosen = [(e[0], e[1], conf[e][0]) for e in kept] + refill
    plan, edges, cmp_edges, ok, mk, _ = plan_cover(Q, cand, target, B, K, T=T, chosen=chosen)
    return plan, edges, cmp_edges, ok, mk, kept, refill


# ---------------- Incremental replanning ----------------

def incremental_replan(P, P_obs, Q, target, D, K, T=None, plan=None, new_edges=(), seed=0,
                       plan_edges=None, state=None, stats=None):
    """Incremental replanning: new edges arrive (after the acyclicity filter) ->
    the affected set = {nodes whose level changes union new nodes union nodes not scheduled in the old plan},
    followed by a transitive closure along prerequisite edges towards the successors, so that the affected set is
    successor-closed: the prerequisites of a frozen node can then only be frozen nodes, and their order in the
    old plan is kept as it was. Frozen nodes keep their semesters; the affected nodes are rescheduled greedily,
    semester by semester (capacity reduced by the frozen occupants; readiness is measured from the frozen
    semesters).

    The node set of the plan and the cycle removal are the same as in full replanning (plan_chain), so the
    incremental and the full plan cover the same node set; feasibility is checked on the cycle-free graph (edges
    on observed cycles are removed by Proposition 4 and not counted as violations).
    The plan is truncated at the semester of the target, as in plan_chain.
    When state is given, it is the old state {needed, P, lvl} stored by the initial planning call (the state
    argument of plan_chain) and is not recomputed; otherwise the old state is recomputed and its time is included
    in t_inc as well. t_inc covers the whole procedure: node set of the updated graph, cycle removal, layering,
    affected-set computation and rescheduling.

    Returns (plan_inc, dev_inc, plan_full, dev_full, t_inc, t_full, (ok_inc, mk_inc), (ok_full, mk_full);
    stats (optional) records affected, frozen and t_state."""
    plan = plan or {}
    P2 = dict(P)
    for u, v, cc, cr in new_edges:
        if (u, v) not in P2 and not would_cycle(P2, u, v):
            P2[(u, v)] = cc
    t0 = time.time()
    if state is not None:
        needed0, Pb, lvl0 = state["needed"], state["P"], state["lvl"]
        t_state = 0.0
    else:
        needed0, _, _ = _plan_nodes(P, P_obs, Q, target, D)
        needed0 |= set(plan)
        Pb = dict(P)
        for e in (plan_edges or ()):
            Pb.setdefault(e, 1.0)
        break_cycles(Pb, needed0)
        needed0, lvl0 = _prune_to_target(Pb, needed0, target)[:2]
        t_state = time.time() - t0
    # after the update: node set and cycle-free graph, consistent with plan_chain(P2, ...)
    needed2, _, _ = _plan_nodes(P2, P_obs, Q, target, D)
    P2b = dict(P2)
    break_cycles(P2b, needed2)
    needed2, lvl2, succ2, pred2 = _prune_to_target(P2b, needed2, target)
    affected = {v for v in needed2 if v not in plan or v not in needed0 or lvl2.get(v) != lvl0.get(v)}
    # A newly arrived edge (u, v) obliges v to follow u even when the level of v does not change and v was
    # already scheduled (possibly in the same semester as u): the nodes that new edges point to are affected.
    affected |= {v for u, v, cc, cr in new_edges if (u, v) in P2b and v in needed2}
    stack = list(affected)
    while stack:
        for w in succ2.get(stack.pop(), ()):
            if w not in affected:
                affected.add(w)
                stack.append(w)
    if T is None:
        T = len(needed2) + len(affected) + 5
    frozen = {v: plan[v] for v in plan if v not in affected and v in needed2}
    frozen_cnt = defaultdict(int)
    for v, s in frozen.items():
        frozen_cnt[s] += 1
    bot2 = {}
    for v in sorted(needed2, key=lambda x: (-lvl2[x], x)):        # critical-path priority (see plan_chain)
        bot2[v] = max((bot2[w] + 1 for w in succ2.get(v, ()) if w in needed2), default=0)

    def _run(key):
        sem = dict(frozen)
        todo = set(needed2) - set(sem)
        # Readiness rule: an affected node v can be placed in semester s iff all its frozen prerequisites are in
        # semesters < s and all its affected prerequisites have been placed in semesters < s.
        # ready_at[v] = 1 + max(semester of the frozen prerequisites) (1 if there is none); pend[v] = number of
        # affected prerequisites not yet scheduled
        ready_at, pend = {}, {}
        for v in todo:
            fr = [sem[u] for u in pred2.get(v, ()) if u in sem]
            ready_at[v] = 1 + max(fr) if fr else 1
            pend[v] = len(pred2.get(v, ())) - len(fr)
        heap = [(ready_at[v], v) for v in todo if pend[v] == 0]     # nodes with unscheduled affected prerequisites enter the queue later
        heapq.heapify(heap)
        ready = []                      # nodes that satisfy the readiness rule and wait for a slot
        for s in range(1, T + 1):
            if not todo:
                break
            while heap and heap[0][0] <= s:
                ready.append(heapq.heappop(heap)[1])
            ready.sort(key=key)
            slots = K - frozen_cnt.get(s, 0)
            if slots <= 0:
                continue
            take, ready = ready[:slots], ready[slots:]
            for v in take:
                sem[v] = s
                todo.discard(v)
                for w in succ2.get(v, ()):
                    if w in pend:
                        pend[w] -= 1
                        if pend[w] == 0:
                            heapq.heappush(heap, (max(s + 1, ready_at[w]), w))
        return sem

    # as in plan_chain: the shorter of the level-first and the critical-path-first schedule
    sem_a = _run(lambda v: (lvl2.get(v, 0), v))
    sem_b = _run(lambda v: (-bot2.get(v, 0), lvl2.get(v, 0), v))
    sem = sem_b if target in sem_b and (target not in sem_a or sem_b[target] < sem_a[target]) else sem_a
    t_inc = time.time() - t0
    ok_inc = target in sem
    plan_inc = {v: s for v, s in sem.items() if s <= sem[target]} if ok_inc else dict(sem)
    ok_inc = ok_inc and _plan_valid(P2b, plan_inc, needed2, K)
    mk_inc = max(plan_inc.values()) if plan_inc else 0
    common = set(plan) & set(plan_inc)
    dev_inc = sum(abs(plan_inc[v] - plan[v]) for v in common) + 2 * len(set(plan) ^ set(plan_inc))
    t0 = time.time()
    plan_full, _, _, ok_full, mk_full, _ = plan_chain(P2, P_obs, Q, [], target, D, 0, K, T, mode="calib", seed=seed)
    t_full = time.time() - t0
    common = set(plan) & set(plan_full)
    dev_full = sum(abs(plan_full[v] - plan[v]) for v in common) + 2 * len(set(plan) ^ set(plan_full))
    ok_full_v = target in plan_full and _plan_valid(P2b, plan_full, needed2, K)
    if stats is not None:
        stats.update(affected=len(affected), frozen=len(frozen), t_state=t_state, needed=len(needed2))
    return plan_inc, dev_inc, plan_full, dev_full, t_inc, t_full, (ok_inc, mk_inc), (ok_full_v, mk_full)


def _plan_valid(P, plan, needed, K):
    """Check that a plan satisfies prerequisite consistency and the capacity constraint."""
    by = defaultdict(int)
    for v, s in plan.items():
        by[s] += 1
    if any(c > K for c in by.values()):
        return False
    for (u, v) in P:
        if u in plan and v in plan and plan[u] >= plan[v]:
            return False
    return True


# ---------------- ILP (small graphs; verifies the optimality of the decomposition) ----------------

def ilp_opt(P, P_obs, Q, cand, target, D, B, K, T, time_limit=60.0):
    """Exact solution with HiGHS: select completed edges within budget B so that the sum of calibrated confidences is maximal (verifies the optimality of the LPDP decomposition)."""
    try:
        from scipy.optimize import milp, LinearConstraint, Bounds
        import numpy as np
    except ImportError:
        return None
    needed, _, _ = horizon_closure_obs(P, Q, target, D)
    cands = [(u, v, cc) for u, v, cc in cand if v in needed][:B + 4]
    nodes = sorted(set(needed) | {u for u, v, cc in cands})
    nid = {v: i for i, v in enumerate(nodes)}
    if len(nodes) < 2 or len(nodes) > 120 or len(nodes) * T > 1500:
        return None
    k = 0
    idx = {}
    for v in nodes:
        for s in range(1, T + 1):
            idx[(v, s)] = k
            k += 1
    yidx = {}
    for u, v, cc in cands:
        yidx[(u, v)] = k
        k += 1
    cvec = np.zeros(k)
    for (u, v), j in yidx.items():
        cvec[j] = next(cc for a, b, cc in cands if (a, b) == (u, v))
    A, lb, ub = [], [], []
    for v in nodes:
        row = np.zeros(k)
        for s in range(1, T + 1):
            row[idx[(v, s)]] = 1
        A.append(row); lb.append(1); ub.append(1)
    for s in range(1, T + 1):
        row = np.zeros(k)
        for v in nodes:
            row[idx[(v, s)]] = 1
        A.append(row); lb.append(0); ub.append(K)
    for u, v in P:
        if u not in nid or v not in nid:
            continue
        row = np.zeros(k)
        for s in range(1, T + 1):
            row[idx[(v, s)]] += s
            row[idx[(u, s)]] -= s
        A.append(row); lb.append(1); ub.append(np.inf)
    M = T + 1
    for (u, v), j in yidx.items():
        row = np.zeros(k)
        row[j] = -M
        for s in range(1, T + 1):
            row[idx[(v, s)]] += s
            row[idx[(u, s)]] -= s
        A.append(row); lb.append(1 - M); ub.append(np.inf)
    # budget: sum of y_e <= B; y_e is tied to the node selection
    row = np.zeros(k)
    for (u, v), j in yidx.items():
        row[j] = 1
    A.append(row); lb.append(0); ub.append(B)
    for (u, v), j in yidx.items():
        for w in (u, v):
            row = np.zeros(k)
            row[j] = 1
            for s in range(1, T + 1):
                row[idx[(w, s)]] -= 1
            A.append(row); lb.append(-np.inf); ub.append(0)
    res = milp(c=-cvec, constraints=LinearConstraint(np.array(A), lb, ub),
               integrality=np.ones(k), bounds=Bounds(0, 1), options={"time_limit": time_limit})
    if not res.success or res.x is None:
        return None
    x = res.x
    chosen = [(u, v) for (u, v), j in yidx.items() if x[j] > 0.5]
    return chosen
