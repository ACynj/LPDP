#!/usr/bin/env python3
"""Supplementary experiments added before submission (2026-12).

(1) Random selection with many seeds: LPDP with random selection is a randomized method, and the result of one seed
    is not a usable baseline. For the nine graphs and the same 30 targets as the main experiment (K=3), S=100 random
    seeds are run; the mean, standard deviation and range of the graph-level hit rate (mean over the runs) are
    reported, and a randomization test gives the significance: LPDP is deterministic, so its P value is the
    two-sided value of a Monte Carlo test with the add-one correction.
    At the instance level, the numbers of instances where LPDP is above / equal to / below the random mean are
    counted, and a paired Wilcoxon signed-rank test is run.
(2) Rank-bucket calibration: on the nine graphs, for the planning relations, the empirical hit rate of each rank
    on the validation set (the
    calibrated confidence) versus the realized hit rate on the test set, and the expected calibration error (ECE)
    and the Brier score before (softmax confidence) and after (rank bucket) calibration.

Writes results/tables/{random_seeds_long.csv, random_seeds_summary.csv, calibration.csv}
In the summary, the hit rate is computed over the instances whose LPDP plan contains completed edges, and the
reliability over all instances (the same protocol as the main experiment)."""
import csv
import os
import random
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

from scipy import stats as st

from lpdp import (CHAIN_RELS, COVER_RELS, PLANNING_RELS, build_chain_instance, build_cover_instance,
                  plan_chain, plan_cover, verify_edges, load, fit_calib, set_calib)

RES = Path(__file__).resolve().parent.parent / "results"
TAB = Path(os.environ.get("LPDP_TABLES") or RES / "tables")   # output directory of the result tables
TAB.mkdir(parents=True, exist_ok=True)

SEED = 0
S = 100                                   # number of random-selection seeds
GRAPHS = [("edu_dm", "chain"), ("edu_geo", "chain"), ("edu_phy", "chain"),
          ("edu_pre", "chain"), ("edu_course", "chain"), ("edu_course_tc", "chain"),
          ("onet_job", "cover"), ("onet_job35", "cover"), ("esco_job", "cover")]
D, B, K = 2, 4, 3


def sample_targets(triples, kind, m=30):
    """Same target sampling as 07_experiments.py (random seed 0)."""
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


def _run(inst, tgt, kind, mode, seed, obs, pool, rels, cover):
    if kind == "chain":
        plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(
            *inst, tgt, D, B, K, T=None, mode=mode, seed=seed)
    else:
        Q, cand = inst
        plan, edges, cmp_edges, ok, mk, Mstar = plan_cover(
            Q, list(cand), tgt, B, K, T=None, mode=mode, seed=seed)
    R, *_ = verify_edges(edges, obs, pool, rels, cover=cover)
    hit = None
    if cmp_edges:
        if cover:
            hits = sum(1 for u, v in cmp_edges if any((u, r, v) in pool for r in rels))
        else:
            hits = sum(1 for u, v in cmp_edges if any((v, r, u) in pool for r in rels))
        hit = hits / len(cmp_edges)
    return R, hit, mk, len(edges)


def _one_graph(args):
    name, kind = args
    meta, triples, preds = load(name)
    set_calib(name, fit_calib(preds))
    targets = sample_targets(triples, kind)
    rels = CHAIN_RELS if kind == "chain" else COVER_RELS
    cover = kind == "cover"
    obs = {(g, r) for g, rel, r in triples["train"] if rel in COVER_RELS} if cover else set()
    rows = []
    for tgt in targets:
        inst = build_cover_instance(name, meta, triples, preds, tgt)[2:4] if cover else \
            build_chain_instance(name, meta, triples, preds, tgt)[:4]
        pool = set(triples["train"] + triples["valid"] + triples["test"])
        R, hit, mk, ne = _run(inst, tgt, kind, "calib", 0, obs, pool, rels, cover)
        rows.append({"graph": name, "target": tgt, "seed": -1, "R": R, "hit": hit, "mk": mk, "edges": ne})
        for s in range(S):
            R, hit, mk, ne = _run(inst, tgt, kind, "random", s, obs, pool, rels, cover)
            rows.append({"graph": name, "target": tgt, "seed": s, "R": R, "hit": hit, "mk": mk, "edges": ne})
    return rows


def run_random_seeds():
    with Pool(min(len(GRAPHS), 9)) as p:
        parts = p.map(_one_graph, GRAPHS)
    rows = [r for part in parts for r in part]
    with open(TAB / "random_seeds_long.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    write_seed_summary(rows)


def summarise_seeds():
    """Rebuild random_seeds_summary.csv from the existing random_seeds_long.csv without rerunning the experiment."""
    rows = []
    for r in csv.DictReader(open(TAB / "random_seeds_long.csv", encoding="utf-8")):
        rows.append({"graph": r["graph"], "target": r["target"], "seed": int(r["seed"]), "hit": None if r["hit"] == "" else float(r["hit"]),
                     "R": float(r["R"]), "mk": float(r["mk"]), "edges": int(r["edges"])})
    write_seed_summary(rows)


def write_seed_summary(rows):
    """Write random_seeds_summary.csv from the per-run results.

    Protocol: the hit rate is defined only on instances whose plan contains completed edges and is averaged over
    the instances whose LPDP plan contains completed edges, as in the main experiment; the reliability and the
    number of semesters are averaged over all instances, as for LPDP in the main experiment. An instance without
    completed edges has reliability 1; if the reliability were averaged only over instances with completed edges it
    would be pushed down as a whole and would not be comparable with the LPDP figure (corrected on 2026-12-10:
    R_rand_mean and R_rand_std were previously computed over the instances with completed edges)."""
    by = defaultdict(list)
    for r in rows:
        by[r["graph"]].append(r)
    summary = []
    for name, _ in GRAPHS:
        rs = by[name]
        lp = {r["target"]: r for r in rs if r["seed"] == -1}
        tg = [t for t, r in lp.items() if r["hit"] is not None]
        per_seed = defaultdict(lambda: {"hit": [], "R": [], "mk": []})
        for r in rs:
            if r["seed"] >= 0:
                if r["target"] in tg and r["hit"] is not None:
                    per_seed[r["seed"]]["hit"].append(r["hit"])
                per_seed[r["seed"]]["R"].append(r["R"])
                per_seed[r["seed"]]["mk"].append(r["mk"])
        hit_s = [sum(v["hit"]) / len(v["hit"]) for v in (per_seed[s] for s in range(S)) if v["hit"]]
        R_s = [sum(v["R"]) / len(v["R"]) for v in (per_seed[s] for s in range(S))]
        hit_lp = sum(lp[t]["hit"] for t in tg) / len(tg)
        R_lp = sum(lp[t]["R"] for t in lp) / len(lp)
        mean = sum(hit_s) / len(hit_s)
        std = (sum((x - mean) ** 2 for x in hit_s) / (len(hit_s) - 1)) ** 0.5
        R_mean = sum(R_s) / len(R_s)
        # tolerance 1e-4: hit rates that agree in the reported precision count as a tie on both sides
        ge = sum(1 for x in hit_s if x >= hit_lp - 1e-4)      # runs in which random selection is not lower than LPDP
        le = sum(1 for x in hit_s if x <= hit_lp + 1e-4)      # runs in which random selection is not higher than LPDP
        n = len(hit_s)
        p_hi = (1 + ge) / (n + 1)                      # significance of LPDP being higher
        p_lo = (1 + le) / (n + 1)                      # significance of LPDP being lower
        p2 = min(1.0, 2 * min(p_hi, p_lo))
        # instance level: LPDP versus the random mean of each instance
        diff = []
        win = tie = loss = 0
        for t in tg:
            xs = [r["hit"] for r in rs if r["seed"] >= 0 and r["target"] == t and r["hit"] is not None]
            m = sum(xs) / len(xs)
            d = lp[t]["hit"] - m
            if d > 1e-12:
                win += 1
            elif d < -1e-12:
                loss += 1
            else:
                tie += 1
            if abs(d) > 1e-12:
                diff.append(d)
        pw = st.wilcoxon(diff).pvalue if len(diff) >= 10 else float("nan")
        summary.append({
            "graph": name, "n_instances": len(tg), "seeds": n,
            "hit_LPDP": round(hit_lp, 4),
            "hit_rand_mean": round(mean, 4), "hit_rand_std": round(std, 4),
            "hit_rand_min": round(min(hit_s), 4), "hit_rand_max": round(max(hit_s), 4),
            "runs_not_lower": ge, "runs_not_higher": le,
            "p_MC_two_sided": round(p2, 4),
            "win": win, "tie": tie, "loss": loss, "p_wilcoxon": round(pw, 4),
            "R_LPDP": round(R_lp, 4), "R_rand_mean": round(R_mean, 4),
            "R_rand_std": round((sum((x - R_mean) ** 2 for x in R_s) / (len(R_s) - 1)) ** 0.5, 4)})
        print(f"[seeds] {name}: LPDP={hit_lp:.3f} rand={mean:.3f}+/-{std:.3f} "
              f"[{min(hit_s):.3f},{max(hit_s):.3f}] not_lower={ge} p={p2:.4f} W/T/L={win}/{tie}/{loss} "
              f"wilcoxon={pw:.4f} | R: LPDP={R_lp:.4f} rand={R_mean:.4f}+/-{(sum((x - R_mean) ** 2 for x in R_s) / (len(R_s) - 1)) ** 0.5:.4f}",
              flush=True)
    with open(TAB / "random_seeds_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)


def run_calibration(topk=None, bins=10, rels=PLANNING_RELS):
    """Rank-bucket calibration of the planning relations (the relations whose completed edges can enter a plan).

    The calibrator of lpdp.fit_calib is fitted on the validation candidates of these relations; the table compares
    its values with the hit rates observed on the test candidates of the same relations, rank by rank, and gives the
    ECE and the Brier score before (softmax confidence, 10 equal-width bins) and after calibration. The top-1 hit
    rate of the completion model is reported over all queries. ECE after calibration = |validation hit rate -
    test hit rate| of each rank, weighted by the number of test candidates of that rank. `topk` defaults to the
    number of candidates per query stored with the predictions."""
    rows = []
    for name, _ in GRAPHS:
        preds = load(name)[2]
        topk = topk or int(preds.get("topk", 5))
        vh, vc, th, tc = [0] * topk, [0] * topk, [0] * topk, [0] * topk
        raw_conf, raw_hit = [], []
        all_v, all_t = [0, 0], [0, 0]                 # top-1 hits and counts over all relations
        for q in preds["queries"]:
            for k, c in enumerate(q["cands"][:topk]):
                if k == 0:
                    if q["split"] == "valid":
                        all_v[0] += c["hit"]; all_v[1] += 1
                    else:
                        all_t[0] += c["hit"]; all_t[1] += 1
                if q["r"] not in rels:
                    continue
                if q["split"] == "valid":
                    vc[k] += 1
                    vh[k] += c["hit"]
                else:
                    tc[k] += 1
                    th[k] += c["hit"]
                    raw_conf.append(c["conf"])
                    raw_hit.append(c["hit"])
        p = fit_calib(preds)                           # calibrated confidence (the same as used in planning)
        N = sum(tc)
        ece_cal = sum(tc[k] * abs(p[k] - th[k] / tc[k]) for k in range(topk)) / N
        ece_raw = 0.0
        for b in range(bins):
            lo, hi = b / bins, (b + 1) / bins
            idx = [i for i, x in enumerate(raw_conf) if (lo <= x < hi) or (b == bins - 1 and x == hi)]
            if idx:
                ece_raw += len(idx) / len(raw_conf) * abs(
                    sum(raw_conf[i] for i in idx) / len(idx) - sum(raw_hit[i] for i in idx) / len(idx))
        brier_raw = sum((x - y) ** 2 for x, y in zip(raw_conf, raw_hit)) / len(raw_conf)
        brier_cal = 0.0
        for q in preds["queries"]:
            if q["split"] == "valid" or q["r"] not in rels:
                continue
            for k, c in enumerate(q["cands"][:topk]):
                brier_cal += (p[k] - c["hit"]) ** 2
        brier_cal /= N
        row = {"graph": name, "n_valid": sum(vc), "n_test": N,
               "top1_valid": round(all_v[0] / all_v[1], 4), "top1_test": round(all_t[0] / all_t[1], 4),
               "ece_raw": round(ece_raw, 4), "ece_calib": round(ece_cal, 4),
               "brier_raw": round(brier_raw, 4), "brier_calib": round(brier_cal, 4),
               "max_gap_calib": round(max(abs(p[k] - th[k] / tc[k]) for k in range(topk)), 4)}
        for k in range(topk):
            row[f"p_calib_{k + 1}"] = round(p[k], 4)
            row[f"test_hit_{k + 1}"] = round(th[k] / tc[k], 4)
            row[f"valid_hit_{k + 1}"] = round(vh[k] / vc[k], 4)
        rows.append(row)
        print(f"[calib] {name}: top1 valid={row['top1_valid']} test={row['top1_test']} "
              f"ECE raw={row['ece_raw']} calib={row['ece_calib']} Brier raw={row['brier_raw']} "
              f"calib={row['brier_calib']} maxgap={row['max_gap_calib']}", flush=True)
    with open(TAB / "calibration.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ======================= Added: horizon sensitivity, expected versus realized reliability =======================
CHAIN_GRAPHS = ["edu_dm", "edu_geo", "edu_phy", "edu_pre", "edu_course", "edu_course_tc"]


def run_horizon_sensitivity():
    """Horizon D in {1, 2, 3} (K=3, B=4, calib mode): plan size, reliability, hit rate of completed edges and semesters."""
    rows = []
    for name in CHAIN_GRAPHS:
        meta, triples, preds = load(name)
        set_calib(name, fit_calib(preds))
        targets = sample_targets(triples, "chain", 30)
        pool = set(triples["train"] + triples["valid"] + triples["test"])
        for Dv in (1, 2, 3):
            ns, es, rs, crs, mks = [], [], [], [], []
            for tgt in targets:
                P, P_obs, Q, cand, _ = build_chain_instance(name, meta, triples, preds, tgt)
                plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(
                    P, P_obs, Q, cand, tgt, Dv, B, K, T=None, mode="calib")
                R, *_ = verify_edges(edges, P_obs, pool, CHAIN_RELS)
                ns.append(len(plan)); es.append(len(edges)); rs.append(R); mks.append(mk)
                if cmp_edges:
                    crs.append(sum(1 for u, v in cmp_edges
                                   if any((v, r, u) in pool for r in CHAIN_RELS)) / len(cmp_edges))
            rows.append({"graph": name, "D": Dv, "avg_nodes": round(sum(ns) / len(ns), 1),
                         "avg_edges": round(sum(es) / len(es), 1),
                         "avg_R": round(sum(rs) / len(rs), 3),
                         "avg_cmpR": round(sum(crs) / len(crs), 3) if crs else "",
                         "avg_makespan": round(sum(mks) / len(mks), 2)})
        print(f"[D-sens] {name} " + " | ".join(
            f"D={r['D']}: nodes={r['avg_nodes']} edges={r['avg_edges']} R={r['avg_R']} hit={r['avg_cmpR']} mk={r['avg_makespan']}"
            for r in rows if r["graph"] == name), flush=True)
    with open(TAB / "D_sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_expected_vs_realized():
    """Expected hit rate of the completed edges estimated from the confidences at planning time versus the realized hit rate on the held-out set (LPDP and LPDP-uncalibrated)."""
    rows = []
    for name, kind in GRAPHS:
        meta, triples, preds = load(name)
        set_calib(name, fit_calib(preds))
        targets = sample_targets(triples, kind, 30)
        pool = set(triples["train"] + triples["valid"] + triples["test"])
        rels = CHAIN_RELS if kind == "chain" else COVER_RELS
        for mode in ("calib", "raw"):
            exp, act = [], []
            for tgt in targets:
                if kind == "chain":
                    P, P_obs, Q, cand, _ = build_chain_instance(name, meta, triples, preds, tgt)
                    plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(
                        P, P_obs, Q, cand, tgt, D, B, K, T=None, mode=mode)
                else:
                    _, _, Q, cand, _ = build_cover_instance(name, meta, triples, preds, tgt)
                    plan, edges, cmp_edges, ok, mk, Mstar = plan_cover(
                        Q, list(cand), tgt, B, K, T=None, mode=mode)
                if not cmp_edges:
                    continue
                conf = {(u, v): (cc if mode == "calib" else cr) for u, v, cc, cr in cand}
                exp.append(sum(conf[e] for e in cmp_edges) / len(cmp_edges))
                if kind == "chain":
                    act.append(sum(1 for u, v in cmp_edges if any((v, r, u) in pool for r in rels)) / len(cmp_edges))
                else:
                    act.append(sum(1 for u, v in cmp_edges if any((u, r, v) in pool for r in rels)) / len(cmp_edges))
            rows.append({"graph": name, "variant": {"calib": "LPDP", "raw": "LPDP-uncalibrated"}[mode], "n": len(exp),
                         "expected": round(sum(exp) / len(exp), 3), "realized": round(sum(act) / len(act), 3),
                         "gap": round(sum(exp) / len(exp) - sum(act) / len(act), 3)})
        print(f"[exp-real] {name}: " + " | ".join(
            f"{r['variant']} expected={r['expected']} realized={r['realized']}" for r in rows if r["graph"] == name),
            flush=True)
    with open(TAB / "expected_vs_realized.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    # Usage: python3 11_submission_supplement.py seeds seedsum calib D expreal (without arguments the first two run)
    #        seedsum: rebuild the summary from the existing random_seeds_long.csv without rerunning
    import sys
    RUNS = {"seeds": run_random_seeds, "seedsum": summarise_seeds, "calib": run_calibration,
            "D": run_horizon_sensitivity, "expreal": run_expected_vs_realized}
    for w in (sys.argv[1:] or ["seeds", "calib"]):
        RUNS[w]()
    print("submission supplement done")
