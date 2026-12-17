#!/usr/bin/env python3
"""Per-instance statistics quoted in the text that the summary tables do not hold (K = 3, B = 4, the main setting).

  1. Recovery detail (the same loop as 07_experiments.run_recovery): the number of instances in which the budget
     was refilled, the number of refilled edges and of those confirmed, their mean calibrated confidence, and the
     instances that still contain a failed completed edge after three rounds.
  2. The realized hit rate, by candidate rank, of the completed edges selected on one graph by LPDP (calibrated
     confidence) and by LPDP-uncalibrated (raw score).

Usage: python3 22_text_details.py [graph for the rank analysis, default edu_course_tc]"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lpdp  # noqa: E402
from lpdp import (CHAIN_RELS, COVER_RELS, _hit, build_chain_instance, build_cover_instance, failed_of, fit_calib,  # noqa: E402
                  load, plan_chain, plan_cover, recover_chain, recover_cover, set_calib, verify_edges)

ex = importlib.import_module("07_experiments")
K, B, D = 3, ex.B, ex.D


def recovery_detail():
    recs = []
    for name, kind in ex.GRAPHS:
        meta, triples, preds = load(name)
        set_calib(name, fit_calib(preds))
        rels = CHAIN_RELS if kind == "chain" else COVER_RELS
        for tgt in ex.sample_targets(triples, kind, m=20):
            if kind == "chain":
                P, P_obs, Q, cand, pool = build_chain_instance(name, meta, triples, preds, tgt)
                plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(P, P_obs, Q, cand, tgt, D, B, K, T=None, mode="calib")
            else:
                _, _, Q, cand, pool = build_cover_instance(name, meta, triples, preds, tgt)
                plan, edges, cmp_edges, ok, mk, Mstar = plan_cover(Q, list(cand), tgt, B, K, T=None, mode="calib")
                P = P_obs = None
            failed = failed_of(cmp_edges, pool, rels, kind == "cover")
            if not failed:
                continue
            bad, cur, ref_conf, ref_ok, rounds = set(), cmp_edges, [], 0, 0
            for _ in range(3):
                rounds += 1
                args = (P, P_obs, Q, cand, tgt, D, B, K, len(plan) + 2, cur, failed, bad) if kind == "chain" else \
                       (Q, cand, tgt, B, K, len(plan) + 2, cur, failed, bad)
                plan2, edges2, cmp2, ok2, mk2, kept, refill = (recover_chain if kind == "chain" else recover_cover)(*args)
                for e in refill:
                    ref_conf.append(e[2])
                    ref_ok += _hit(e[0], e[1], pool, rels, kind == "cover")
                cur = cmp2
                failed = failed_of(cur, pool, rels, kind == "cover")
                if not failed:
                    break
            recs.append({"graph": name, "rounds": rounds, "failed_left": len(failed), "n_ref": len(ref_conf),
                         "n_ref_ok": ref_ok, "conf": ref_conf})
    n = len(recs)
    with_refill = [r for r in recs if r["n_ref"]]
    conf = [c for r in recs for c in r["conf"]]
    print(f"recovery: {n} instances | refilled in {len(with_refill)} | refilled edges {len(conf)} | confirmed "
          f"{sum(r['n_ref_ok'] for r in recs)} | mean calibrated confidence {sum(conf) / len(conf):.2f}")
    for g in sorted(set(r["graph"] for r in recs)):
        rs = [r for r in recs if r["graph"] == g]
        print(f"   {g:14s} n={len(rs):2d} refilled in {sum(1 for r in rs if r['n_ref'])} instances, "
              f"{sum(r['n_ref'] for r in rs)} edges, {sum(r['n_ref_ok'] for r in rs)} confirmed; "
              f"still failed after 3 rounds: {sum(1 for r in rs if r['rounds'] == 3 and r['failed_left'])}; "
              f"mean failed left {sum(r['failed_left'] for r in rs) / len(rs):.2f}")
    print(f"   still failed after 3 rounds, all graphs: {sum(1 for r in recs if r['rounds'] == 3 and r['failed_left'])}")
    return recs


def rank_hits(name):
    meta, triples, preds = load(name)
    calib = fit_calib(preds)
    set_calib(name, calib)
    out = {"calib": {}, "raw": {}}
    for tgt in ex.sample_targets(triples, "chain", m=30):
        P, P_obs, Q, cand, pool = build_chain_instance(name, meta, triples, preds, tgt)
        for mode in ("calib", "raw"):
            plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(P, P_obs, Q, cand, tgt, D, B, K, T=None, mode=mode)
            conf = {(u, v): cc for u, v, cc, cr in cand}
            for e in cmp_edges:
                cc = conf[e]
                rank = calib.index(cc) + 1 if cc in calib else 0
                h = out[mode].setdefault(rank, [0, 0])
                h[0] += _hit(e[0], e[1], pool, CHAIN_RELS, False)
                h[1] += 1
    for mode, label in (("calib", "LPDP"), ("raw", "LPDP-uncalibrated")):
        rates = [f"{k}:{v[0] / v[1]:.2f}({v[1]})" for k, v in sorted(out[mode].items())]
        vals = [v[0] / v[1] for v in out[mode].values() if v[1] >= 5]
        print(f"{name} {label}: hit rate by rank (count) {' '.join(rates)} | range over ranks with >=5 edges "
              f"{min(vals):.2f}-{max(vals):.2f}")


if __name__ == "__main__":
    recovery_detail()
    rank_hits(sys.argv[1] if len(sys.argv) > 1 else "edu_course_tc")
