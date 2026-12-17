#!/usr/bin/env python3
"""LPDP comparison experiments (v3: top-5 candidate pool + rank-bucket calibration + acyclicity filter).

Writes results/tables/{main_comparison,recovery,incremental,ilp_comparison,scaling}.csv"""
import csv
import os
import math
import random
import time
from pathlib import Path

from lpdp import (CHAIN_RELS, COVER_RELS, PROC, build_chain_instance,
                  build_cover_instance, horizon_closure_obs, plan_chain,
                  plan_cover, verify_edges, failed_of, recover_chain,
                  recover_cover, incremental_replan, ilp_opt, layering,
                  min_makespan, load, fit_calib, set_calib, would_cycle, _plan_nodes, _hit)

RES = Path(__file__).resolve().parent.parent / "results"
TAB = Path(os.environ.get("LPDP_TABLES") or RES / "tables")   # output directory of the result tables
TAB.mkdir(parents=True, exist_ok=True)

SEED = 0
GRAPHS = [("edu_dm", "chain"), ("edu_geo", "chain"), ("edu_phy", "chain"),
          ("edu_pre", "chain"), ("edu_course", "chain"), ("edu_course_tc", "chain"),
          ("onet_job", "cover"), ("onet_job35", "cover"), ("esco_job", "cover")]
D, B = 2, 4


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


def run_main():
    rows = []
    for name, kind in GRAPHS:
        meta, triples, preds = load(name)
        set_calib(name, fit_calib(preds))
        targets = sample_targets(triples, kind)
        for K in (3, 5):
            for method in ["LPDP", "LPDP-uncalibrated", "Random"]:
                rs, srs, mks, crs, cyc = [], [], [], [], []
                for tgt in targets:
                    if kind == "chain":
                        P, P_obs, Q, cand, pool = build_chain_instance(name, meta, triples, preds, tgt)
                        mode = {"LPDP": "calib", "LPDP-uncalibrated": "raw", "Random": "random"}[method]
                        st = {}
                        plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(
                            P, P_obs, Q, cand, tgt, D, B, K, T=None, mode=mode, stats=st)
                        cyc.append(st.get("cycle_edges", 0))
                        R, *_ = verify_edges(edges, P_obs, pool, CHAIN_RELS)
                    else:
                        _, _, Q, cand, pool = build_cover_instance(name, meta, triples, preds, tgt)
                        mode = {"LPDP": "calib", "LPDP-uncalibrated": "raw", "Random": "random"}[method]
                        plan, edges, cmp_edges, ok, mk, Mstar = plan_cover(
                            Q, cand, tgt, B, K, T=None, mode=mode)
                        obs = {(g, r) for g, rel, r in triples["train"] if rel in COVER_RELS}
                        R, *_ = verify_edges(edges, obs, pool, COVER_RELS, cover=True)
                    cr = cmp_hit_rate(cmp_edges, pool, kind)
                    rs.append(R)
                    srs.append(int(ok and mk <= Mstar + 2))
                    mks.append(mk)
                    if cr is not None:
                        crs.append(cr)
                n = len(rs)
                if not n:
                    continue
                rows.append({"graph": name, "K": K, "method": method, "n": n,
                             "budget_success": round(sum(srs) / n, 3),
                             "avg_R": round(sum(rs) / n, 3),
                             "avg_cmpR": round(sum(crs) / len(crs), 3) if crs else "",
                             "avg_makespan": round(sum(mks) / n, 2),
                             "avg_cycle_edges": round(sum(cyc) / n, 2)})
        print(f"[main] {name} done", flush=True)
    with open(TAB / "main_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_recovery():
    """Failure recovery (revised 2026-12-17 to follow the description in the paper; see lpdp.recover_chain and
    lpdp.recover_cover).

    Twenty targets are sampled per graph; a target is kept only if its initial plan contains a completed edge that
    fails verification.
    LPDP: at most 3 recovery rounds; each round = verify the completed edges of the current plan -> delete the failed
    edges (never selected again) -> refill (remaining candidates with calibrated confidence >= 0.5, in descending
    order of confidence, acyclicity filter) -> reschedule; the loop stops early once all completed edges pass.
    NoRec: the initial plan is kept.
    Writes results/tables/recovery.csv."""
    rows = []
    for name, kind in GRAPHS:
        meta, triples, preds = load(name)
        set_calib(name, fit_calib(preds))
        targets = sample_targets(triples, kind, m=20)
        for K in (3, 5):
            recs = []                                  # one record per target, shared by the two methods
            for tgt in targets:
                if kind == "chain":
                    P, P_obs, Q, cand, pool = build_chain_instance(name, meta, triples, preds, tgt)
                    plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(
                        P, P_obs, Q, cand, tgt, D, B, K, T=None, mode="calib")
                    R0, *_ = verify_edges(edges, P_obs, pool, CHAIN_RELS)
                    failed = failed_of(cmp_edges, pool, CHAIN_RELS)
                    if not failed:
                        continue
                    bad, cur, n_ref, n_ref_ok, rounds = set(), cmp_edges, 0, 0, 0
                    for _ in range(3):
                        rounds += 1
                        plan2, edges2, cmp2, ok2, mk2, kept, refill = recover_chain(
                            P, P_obs, Q, cand, tgt, D, B, K, len(plan) + 2, cur, failed, bad)
                        n_ref += len(refill)
                        n_ref_ok += sum(1 for e in refill if _hit(e[0], e[1], pool, CHAIN_RELS, False))
                        cur = cmp2
                        failed = failed_of(cur, pool, CHAIN_RELS)
                        if not failed:
                            break
                    R1, *_ = verify_edges(edges2, P_obs, pool, CHAIN_RELS)
                    fr = len(failed)
                    nd = len(edges2) - len(edges)
                    n_cmp1 = len(cmp2)
                else:
                    _, _, Q, cand, pool = build_cover_instance(name, meta, triples, preds, tgt)
                    plan, edges, cmp_edges, ok, mk, Mstar = plan_cover(
                        Q, list(cand), tgt, B, K, T=None, mode="calib")
                    obs = {(g, r) for g, rel, r in triples["train"] if rel in COVER_RELS}
                    R0, *_ = verify_edges(edges, obs, pool, COVER_RELS, cover=True)
                    failed = failed_of(cmp_edges, pool, COVER_RELS, cover=True)
                    if not failed:
                        continue
                    bad, cur, n_ref, n_ref_ok, rounds = set(), cmp_edges, 0, 0, 0
                    for _ in range(3):
                        rounds += 1
                        plan2, edges2, cmp2, ok2, mk2, kept, refill = recover_cover(
                            Q, cand, tgt, B, K, len(plan) + 2, cur, failed, bad)
                        n_ref += len(refill)
                        n_ref_ok += sum(1 for e in refill if _hit(e[0], e[1], pool, COVER_RELS, True))
                        cur = cmp2
                        failed = failed_of(cur, pool, COVER_RELS, cover=True)
                        if not failed:
                            break
                    R1, *_ = verify_edges(edges2, obs, pool, COVER_RELS, cover=True)
                    fr = len(failed)
                    nd = len(edges2) - len(edges)
                    n_cmp1 = len(cmp2)
                n_cmp0 = len(cmp_edges)
                recs.append({"R0": R0, "R1": R1, "failed0": len(failed_of(cmp_edges, pool, CHAIN_RELS if kind == "chain" else COVER_RELS, kind == "cover")),
                             "failed1": fr, "nd": nd, "n_cmp0": n_cmp0, "n_cmp1": n_cmp1,
                             "n_ref": n_ref, "n_ref_ok": n_ref_ok, "rounds": rounds})
            n = len(recs)
            if not n:
                continue
            mean = lambda key: sum(r[key] for r in recs) / n       # noqa: E731
            rows.append({"graph": name, "K": K, "method": "LPDP", "n": n,
                         "initial_R": round(mean("R0"), 3), "final_R": round(mean("R1"), 3),
                         "avg_failed_remaining": round(mean("failed1"), 2),
                         "edge_delta": round(mean("nd"), 2),
                         "avg_cmp_before": round(mean("n_cmp0"), 2), "avg_cmp_after": round(mean("n_cmp1"), 2),
                         "avg_refilled": round(mean("n_ref"), 2), "avg_refilled_ok": round(mean("n_ref_ok"), 2),
                         "avg_rounds": round(mean("rounds"), 2)})
            rows.append({"graph": name, "K": K, "method": "NoRec", "n": n,
                         "initial_R": round(mean("R0"), 3), "final_R": round(mean("R0"), 3),
                         "avg_failed_remaining": round(mean("failed0"), 2), "edge_delta": 0,
                         "avg_cmp_before": round(mean("n_cmp0"), 2), "avg_cmp_after": round(mean("n_cmp0"), 2),
                         "avg_refilled": 0, "avg_refilled_ok": 0, "avg_rounds": 0})
        print(f"[recovery] {name} done", flush=True)
    with open(TAB / "recovery.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _plan_dev(a, b):
    """Deviation between two plans: the sum of the semester differences of the common nodes plus twice the size of the symmetric difference of the node sets."""
    common = set(a) & set(b)
    return sum(abs(a[v] - b[v]) for v in common) + 2 * len(set(a) ^ set(b))


def run_incremental():
    """Incremental replanning (hold-out and release).

    For each target, 15% of the observed prerequisite edges inside the full node set of its plan (at most 25 edges,
    excluding the edge that points to the target itself) are declared to arrive late; the initial planning does not
    use them. Once the plan is built, these edges arrive and incremental replanning is compared with full
    replanning.
    - The updated graph = observed edges + completed edges selected by the initial plan + newly arrived edges; both
      methods plan on the same updated graph.
    - Both sides are timed end to end (the incremental side includes the node set of the updated graph, cycle
      removal, layering, affected-set computation and rescheduling; the old state, e.g. the levels of the initial
      plan, is a by-product of the initial planning); the minimum of 5 runs is reported.
    - The time of the incremental side without reusing the old state (recomputing it) is listed separately as a check."""
    rows = []
    for name in ["edu_dm", "edu_geo", "edu_phy", "edu_pre", "edu_course", "edu_course_tc"]:
        meta, triples, preds = load(name)     # the six chain-type graphs (extended from two in 2026-12; the cover-type graphs have no prerequisite chain to delay)
        set_calib(name, fit_calib(preds))
        targets = sample_targets(triples, "chain", m=12)
        for tgt in targets:
            P, P_obs, Q, cand, pool = build_chain_instance(name, meta, triples, preds, tgt)
            universe, _, _ = _plan_nodes(P, P_obs, Q, tgt, D)
            rng = random.Random(7)
            held = [e for e in sorted(P_obs) if e[1] in universe and e[1] != tgt and rng.random() < 0.15][:25]
            if not held:
                continue
            held_set = set(held)
            P0 = {e: c for e, c in P.items() if e not in held_set}
            P_obs0 = P_obs - held_set
            state = {}
            plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(
                P0, P_obs0, Q, cand, tgt, D, B, 3, T=None, mode="calib", state=state)
            new_edges = [(u, v, 1.0, 1.0) for u, v in held]
            P1 = dict(state["P"])                      # graph actually used by the initial planning (observed edges + selected completed edges)
            st, best = {}, None
            for _ in range(5):
                res = incremental_replan(P1, P_obs0, Q, tgt, D, 3, T=None, plan=plan, new_edges=new_edges,
                                         plan_edges=edges, state=state, stats=st)
                plan_inc, dev_inc, plan_full, dev_full, t_inc, t_full, (ok_inc, mk_inc), (ok_full, mk_full) = res
                if best is None or (t_inc + t_full) < (best[4] + best[5]):
                    best = res
                if best is not None and best[4] > res[4]:
                    best = list(best); best[4] = res[4]; best = tuple(best)
                if best[5] > res[5]:
                    best = list(best); best[5] = res[5]; best = tuple(best)
            plan_inc, dev_inc, plan_full, dev_full, t_inc, t_full, (ok_inc, mk_inc), (ok_full, mk_full) = best
            assert dev_inc == _plan_dev(plan_inc, plan) and dev_full == _plan_dev(plan_full, plan)
            t_nc = incremental_replan(P1, P_obs0, Q, tgt, D, 3, T=None, plan=plan, new_edges=new_edges,
                                      plan_edges=edges)[4]
            rows.append({"graph": name, "target": tgt[:24], "plan_size": len(plan),
                         "new_edges": len(held), "nodes_updated": len(plan_full),
                         "affected": st["affected"], "frozen": st["frozen"],
                         "mk_inc": mk_inc, "mk_full": mk_full,
                         "valid_inc": int(ok_inc), "valid_full": int(ok_full),
                         "nodes_inc": len(plan_inc), "nodes_full": len(plan_full),
                         "dev_inc": dev_inc, "dev_full": dev_full,
                         "time_inc_ms": round(t_inc * 1000, 3), "time_full_ms": round(t_full * 1000, 3),
                         "time_inc_nocache_ms": round(t_nc * 1000, 3)})
            print(f"[incremental] {name} {tgt[:24]} affected={st['affected']}/{len(plan)} "
                  f"t_inc={t_inc*1e3:.3f}ms t_full={t_full*1e3:.3f}ms", flush=True)
        print(f"[incremental] {name} done", flush=True)
    with open(TAB / "incremental.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_ilp():
    rows = []
    for name in ["edu_dm", "edu_geo", "edu_phy", "edu_pre"]:
        meta, triples, preds = load(name)
        set_calib(name, fit_calib(preds))
        targets = sample_targets(triples, "chain", m=15)
        for tgt in targets:
            P, P_obs, Q, cand, pool = build_chain_instance(name, meta, triples, preds, tgt)
            plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(
                P, P_obs, Q, cand, tgt, D, B, 3, T=None, mode="calib")
            if not cmp_edges:
                continue
            # the ILP and LPDP use the same set of acyclic candidates
            needed, _, _ = horizon_closure_obs(P, Q, tgt, D)
            safe = []
            Pw = dict(P)
            for u, v, cc, cr in sorted([c for c in cand if c[1] in needed], key=lambda x: -x[2]):
                if would_cycle(Pw, u, v):
                    continue
                Pw[(u, v)] = cc
                safe.append((u, v, cc))
            ilp_chosen = ilp_opt(P, P_obs, Q, safe, tgt, D, B, 3, Mstar + 2)
            if ilp_chosen is None:
                continue
            lpdp_set = set(cmp_edges)
            ilp_set = set(ilp_chosen)
            conf_lpdp = round(sum(cc for u, v, cc, cr in cand if (u, v) in lpdp_set), 4)
            conf_ilp = round(sum(cc for u, v, cc, cr in cand if (u, v) in ilp_set), 4)
            rows.append({"graph": name, "target": tgt[:24], "agree": int(lpdp_set == ilp_set),
                         "conf_LPDP": conf_lpdp, "conf_ILP": conf_ilp,
                         "n_cmp_LPDP": len(lpdp_set), "n_cmp_ILP": len(ilp_set)})
        print(f"[ilp] {name} done", flush=True)
    with open(TAB / "ilp_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_scaling():
    """Synthetic scaling experiment: random layered DAG (8 levels, about 2.5n edges) in which all requirement
    elements of the target are also its prerequisites, so the plan covers the whole prerequisite closure of the
    target. Local evolution: the new prerequisite edges all point to one node inside the plan (changing its level
    and the subtree of its successors); incremental and full replanning are compared. Both methods are timed end to
    end on the same updated graph (same protocol as run_incremental); the minimum of 5 runs is reported."""
    rows = []
    rng = random.Random(42)
    for n in (100, 200, 500, 1000, 2000):
        L = 8
        per = max(n // L, 1)
        nodes = list(range(n))
        lvl = [min(i // per, L - 1) for i in nodes]
        P, P_obs = {}, set()
        for i in nodes:
            cnt = 0
            for j in nodes:
                if lvl[j] == lvl[i] + 1 and rng.random() < 6 / per:
                    P[(i, j)] = 1.0
                    P_obs.add((i, j))
                    cnt += 1
                    if cnt >= 3:
                        break
        target = max(nodes)
        Q = {(target, i): 1.0 for i in nodes if i != target and lvl[i] == L - 1 and rng.random() < 0.5}
        if not Q:
            Q = {(target, nodes[-2]): 1.0}
        for (g, r) in Q:                       # the requirement elements are the prerequisites of the target
            P[(r, g)] = 1.0
            P_obs.add((r, g))
        state = {}
        plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(
            P, P_obs, Q, [], target, L, 0, 5, T=None, mode="calib", state=state)
        assert ok and mk <= Mstar, (n, ok, mk, Mstar)      # semesters do not exceed the M* of layered packing (it can be smaller after back-filling)
        # local evolution: the new edges all point to one planned node j (a single new course / prerequisite arrives), changing only the levels of j and its successor subtree
        j = rng.choice([x for x in sorted(plan) if 2 <= lvl[x] <= L - 2])
        new_edges = []
        Pw = dict(P)
        for i in nodes:
            if lvl[i] - lvl[j] >= 2 and (i, j) not in Pw and not would_cycle(Pw, i, j):
                Pw[(i, j)] = 1.0
                new_edges.append((i, j, 1.0, 1.0))
                if len(new_edges) >= max(3, n // 100):
                    break
        P1 = dict(state["P"])
        st, best = {}, None
        for _ in range(5):
            res = incremental_replan(P1, P_obs, Q, target, L, 5, T=None, plan=plan, new_edges=new_edges,
                                     plan_edges=edges, state=state, stats=st)
            if best is None or (res[4] + res[5]) < (best[4] + best[5]):
                best = res
            t_inc = min(best[4], res[4]); t_full = min(best[5], res[5])
            best = list(best); best[4], best[5] = t_inc, t_full; best = tuple(best)
        plan_inc, dev_inc, plan_full, dev_full, t_inc, t_full, (ok_inc, mk_inc), (ok_full, mk_full) = best
        rows.append({"n": n, "edges": len(P), "plan_size": len(plan),
                     "nodes_updated": len(plan_full), "new_edges": len(new_edges),
                     "affected": st["affected"], "frozen": st["frozen"],
                     "mk_inc": mk_inc, "mk_full": mk_full,
                     "valid_inc": int(ok_inc), "valid_full": int(ok_full),
                     "dev_inc": dev_inc, "dev_full": dev_full,
                     "time_inc_ms": round(t_inc * 1000, 3), "time_full_ms": round(t_full * 1000, 3)})
        print(f"[scaling] n={n} plan={len(plan)} affected={st['affected']} "
              f"t_inc={t_inc*1e3:.2f}ms t_full={t_full*1e3:.2f}ms", flush=True)
    with open(TAB / "scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["main", "recovery", "incremental", "ilp", "scaling"]
    for w in which:
        {"main": run_main, "recovery": run_recovery, "incremental": run_incremental,
         "ilp": run_ilp, "scaling": run_scaling}[w]()
    print("all experiments done")
