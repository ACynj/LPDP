#!/usr/bin/env python3
"""Instance-level analysis of the selection gain: on which instances confidence-aware selection helps, and whether
the gain can be predicted at planning time.

Background: with 100 random seeds, the hit rate of completed edges of LPDP is significantly higher than that of
random selection on OnetJob only. By Proposition 3, a gain needs two conditions at once:
  (1) room to select: more acyclic candidates than the risk budget B, otherwise every order selects all of them and
      LPDP and random selection coincide by construction;
  (2) candidates of different quality: the calibrated confidences of the candidates differ, otherwise ranking by
      confidence carries no information.
For each instance, the same selection function as the planner (lpdp.select_candidates / the selection part of
plan_cover) computes:
  n_cand, n_acyclic            number of candidates, number of acyclic candidates
  g_pred                       expected gain computed at planning time from the calibrated confidences: the mean
                               calibrated confidence of the edges selected by LPDP minus the mean over 100 random seeds
                               of the same quantity for the randomly selected edges (the expected difference in hit
                               rate under Proposition 3)
and this is compared with the realized gain in random_seeds_long.csv (LPDP hit rate minus the mean of 100 random runs).
Writes results/tables/selection_gain.csv (one row per instance), selection_gain_summary.csv (grouped summary) and
a summary print-out.
Usage: python3 13_selection_gain.py [B] [--csv-only]
      B defaults to 4 (the main-experiment setting); other budgets use the output directory of 14_budget_vs_random.py;
      --csv-only rebuilds the summary from the existing selection_gain.csv without recomputing the selections."""
import csv
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as st

from lpdp import (CHAIN_RELS, COVER_RELS, build_chain_instance, build_cover_instance, fit_calib, horizon_closure_obs,
                  load, select_candidates, set_calib)

SEED, S = 0, 100
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
D, B = 2, int(ARGS[0]) if ARGS else 4
TAB = Path(os.environ.get("LPDP_TABLES") or Path(__file__).resolve().parent.parent / "results" / "tables")
if B != 4:
    TAB = TAB / f"budget_B{B}"                 # output directory of 14_budget_vs_random.py
GRAPHS = [("edu_dm", "chain"), ("edu_geo", "chain"), ("edu_phy", "chain"), ("edu_pre", "chain"),
          ("edu_course", "chain"), ("edu_course_tc", "chain"), ("onet_job", "cover"), ("onet_job35", "cover"),
          ("esco_job", "cover")]
INT_COLS = ("n_cand", "n_acyclic", "n_lp", "room", "rand_ge", "n_rand", "wins", "losses")
FIELDNAMES = ["graph", "target", "n_cand", "n_acyclic", "n_lp", "room", "exp_lp", "g_pred", "hit_lp",
              "hit_rand_mean", "g_real", "rand_ge", "n_rand", "wins", "losses"]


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


def chosen_sets(kind, inst, tgt):
    """Return (edges selected by LPDP [(u, v, cc)], edges selected by each random seed [[(u, v, cc)]...], number of
    acyclic candidates); step by step the same as the selection part of the planner."""
    if kind == "chain":
        P, _P_obs, Q, cand, _pool = inst
        needed, _, _ = horizon_closure_obs(P, Q, tgt, D)
        C = [c for c in cand if c[1] in needed]
        n_acy = len(select_candidates(list(C), P, 10 ** 6, "calib", random.Random(0)))   # computed first: the random mode shuffles C in place
        lp = select_candidates(C, P, B, "calib", random.Random(0))
        rnd = [select_candidates(list(C), P, B, "random", random.Random(s)) for s in range(S)]
        return lp, rnd, n_acy, len(C)
    _a, _b, Q, cand, _pool = inst
    top3 = lambda xs: [(u, v, cc) for u, v, cc, _cr in xs]
    lp = top3(sorted(cand, key=lambda x: (-x[2], -x[3]))[:B])      # selection part of plan_cover: sort and take the first B
    rnd = []
    for s in range(S):
        c = list(cand)
        random.Random(s).shuffle(c)
        rnd.append(top3(c[:B]))
    return lp, rnd, len(cand), len(cand)


def compute():
    real = defaultdict(dict)
    for r in csv.DictReader(open(TAB / "random_seeds_long.csv", encoding="utf-8")):
        real[(r["graph"], r["target"])][int(r["seed"])] = None if r["hit"] == "" else float(r["hit"])
    rows = []
    for name, kind in GRAPHS:
        meta, triples, preds = load(name)
        set_calib(name, fit_calib(preds))
        for tgt in sample_targets(triples, kind):
            inst = build_chain_instance(name, meta, triples, preds, tgt) if kind == "chain" else \
                build_cover_instance(name, meta, triples, preds, tgt)
            lp, rnd, n_acy, n_cand = chosen_sets(kind, inst, tgt)
            h = real[(name, tgt)]
            if h[-1] is None:                     # instances whose LPDP plan has no completed edge do not enter the hit-rate statistics (same protocol as the main experiment)
                continue
            e_lp = sum(c for _u, _v, c in lp) / len(lp) if lp else float("nan")
            e_r = [sum(c for _u, _v, c in x) / len(x) for x in rnd if x]
            g_pred = e_lp - sum(e_r) / len(e_r) if e_r else float("nan")
            hs = [x for x in (h[s] for s in range(S)) if x is not None]
            rows.append({
                "graph": name, "target": tgt, "n_cand": n_cand, "n_acyclic": n_acy, "n_lp": len(lp),
                "room": int(n_acy > B), "exp_lp": round(e_lp, 4), "g_pred": round(g_pred, 4),
                "hit_lp": h[-1], "hit_rand_mean": round(sum(hs) / len(hs), 4) if hs else "",
                "g_real": round(h[-1] - sum(hs) / len(hs), 4) if hs else "",
                "rand_ge": sum(1 for x in hs if x >= h[-1]), "n_rand": len(hs),
                "wins": sum(1 for x in hs if x < h[-1] - 1e-12),      # runs in which random selection is below LPDP
                "losses": sum(1 for x in hs if x > h[-1] + 1e-12)})   # runs in which random selection is above LPDP
        print(f"[{name}] instances {sum(1 for r in rows if r['graph'] == name)}", flush=True)
    with open(TAB / "selection_gain.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(rows)
    return rows


def load_rows():
    rows = []
    for r in csv.DictReader(open(TAB / "selection_gain.csv", encoding="utf-8")):
        for k in INT_COLS:
            r[k] = int(r[k])
        for k in ("exp_lp", "g_pred", "hit_lp"):
            r[k] = float(r[k])
        for k in ("hit_rand_mean", "g_real"):
            r[k] = float(r[k]) if r[k] != "" else ""
        rows.append(r)
    return rows


def summarise(rows):
    """Grouped summary: printed and written to selection_gain_summary.csv (the test results quoted in the paper are taken from this table)."""
    S = []

    def wilcoxon_p(gr):
        nz = [x for x in gr if abs(x) > 1e-12]                 # instances equal to the random mean do not enter the signed-rank test
        return st.wilcoxon(nz).pvalue if len(nz) >= 10 else float("nan")

    def pooled(xs):
        """Stratified pooled test: within one instance LPDP is comparable with each random run; under H0 the numbers of runs
        where "random is below LPDP" and where "random is above LPDP" should be equal."""
        w = sum(r["wins"] for r in xs); l = sum(r["losses"] for r in xs)
        return w, l, (st.binomtest(w, w + l).pvalue if w + l else float("nan"))

    def boot_ci(xs):
        """Bootstrap with the graph as the cluster: the instances of one graph share one calibration and cannot be treated as independent samples."""
        gs = sorted({r["graph"] for r in xs})
        by = {g: [r["g_real"] for r in xs if r["graph"] == g] for g in gs}
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(20000):
            pick = rng.integers(0, len(gs), len(gs))
            boots.append(sum(x for k in pick for x in by[gs[k]]) / sum(len(by[gs[k]]) for k in pick))
        return np.percentile(boots, [2.5, 97.5])

    def record(key, xs, note=""):
        if not xs:
            print(f"{key}: 0 instances")
            return []
        gp = [r["g_pred"] for r in xs]; gr = [r["g_real"] for r in xs]
        above = sum(1 for x in gr if x > 1e-12); below = sum(1 for x in gr if x < -1e-12)
        graphs = sorted({r["graph"] for r in xs})
        w, l, pp = pooled(xs); pw = wilcoxon_p(gr)
        S.append({
            "scope": key, "note": note, "n": len(xs), "n_graphs": len(graphs),
            "n_no_room": sum(1 for r in xs if r["room"] == 0),
            "g_pred_mean": round(sum(gp) / len(gp), 4), "g_real_mean": round(sum(gr) / len(gr), 4),
            "lpdp_above": above, "lpdp_below": below, "lpdp_equal": len(xs) - above - below,
            "lpdp_above_all_random_runs": sum(1 for r in xs if r["rand_ge"] == 0),
            "wilcoxon_p": round(pw, 4) if pw == pw else "",
            "graph_mean_positive": sum(1 for g in graphs if sum(r["g_real"] for r in xs if r["graph"] == g) > 0),
            "rand_runs_below": w, "rand_runs_above": l, "pooled_p": round(pp, 4) if pp == pp else "",
            "spearman_rho": "", "spearman_p": "", "ci_lo": "", "ci_hi": "",
        })
        print(f"{key}: {len(xs)} instances ({len(graphs)} graphs) | mean expected gain {sum(gp) / len(gp):+.4f}, "
              f"mean realized gain {sum(gr) / len(gr):+.4f} | LPDP above the random mean {above}, below {below}, "
              f"equal {len(xs) - above - below} | above all random runs {S[-1]['lpdp_above_all_random_runs']} | "
              f"graphs with a positive mean {S[-1]['graph_mean_positive']}/{len(graphs)} | instance-level Wilcoxon p={pw:.4f} | "
              f"random runs below LPDP {w}, above {l}; pooled binomial test p={pp:.3g}")
        return xs

    print()
    record("all", rows, "All instances whose plans contain completed edges")
    record("no_room", [r for r in rows if r["room"] == 0], "At most B acyclic candidates: every order selects all of them")
    c = record("effective", [r for r in rows if r["room"] == 1 and r["g_pred"] > 1e-9], "Room to select and positive expected gain")
    if c:
        lo, hi = boot_ci(c)
        S[-1]["ci_lo"], S[-1]["ci_hi"] = round(float(lo), 4), round(float(hi), 4)
        print(f"  effective class: mean realized gain {S[-1]['g_real_mean']:+.4f}; bootstrap 95% CI with the graph as the cluster [{lo:+.4f}, {hi:+.4f}]")
        if len(c) >= 10:
            rho = st.spearmanr([r["g_pred"] for r in c], [r["g_real"] for r in c])
            S[-1]["spearman_rho"], S[-1]["spearman_p"] = round(float(rho.statistic), 4), round(float(rho.pvalue), 4)
            print("  Spearman correlation between expected and realized gain in the effective class:", rho)
    record("no_diff", [r for r in rows if r["room"] == 1 and r["g_pred"] <= 1e-9], "Room to select but zero expected gain")
    print()
    for lo_, hi_ in ((0, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 1.01)):
        record(f"effective_pred_{lo_:.2f}_{min(hi_, 1):.2f}", [r for r in c if lo_ < r["g_pred"] <= hi_],
               f"Instances of the effective class with expected gain in ({lo_:.2f}, {min(hi_, 1):.2f}]")
    print()
    for g in sorted({r["graph"] for r in c}):
        record(f"effective_without_{g}", [r for r in c if r["graph"] != g], "Pooled test over the effective class without this graph")
    print()
    for g, _ in GRAPHS:
        xs = record(g, [r for r in rows if r["graph"] == g], "All instances of one graph")
        if xs:
            n1 = sum(1 for r in xs if r["room"] == 0); n2 = sum(1 for r in xs if r["room"] == 1 and r["g_pred"] <= 1e-9)
            print(f"  no room {n1}, no difference {n2}, effective {len(xs) - n1 - n2}")
    with open(TAB / "selection_gain_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(S[0].keys()))
        w.writeheader()
        w.writerows(S)


if __name__ == "__main__":
    summarise(load_rows() if "--csv-only" in sys.argv else compute())
