#!/usr/bin/env python3
"""Comparison of calibration methods for the confidence of completed edges.

Every calibrator is fitted on the validation candidates of the planning relations and evaluated on the test
candidates of the same relations (the top-5 candidates of every query):
  raw          softmax confidence of the completion model, no calibration
  rank-bucket  the calibrator used by LPDP: the Laplace-smoothed empirical hit rate of each rank
  platt        logistic regression on the logit (two parameters, fitted by maximum likelihood)
  isotonic     isotonic regression (pool-adjacent-violators) of the hit indicator on the logit

Reported per graph and calibrator: the equal-width (10 bins) expected calibration error and the Brier score on the
test candidates, and the plans obtained when LPDP plans with that calibrator (D=2, B=4, K=3, the same 30 targets
as the main experiment): the mean hit rate of the completed edges (instances whose plan contains completed edges),
the mean reliability R and the mean number of semesters (all instances), the hit rate expected at planning time
(the mean calibrated confidence of the selected completed edges) and its gap to the realized hit rate.
calibration_methods_instances.csv holds the per-instance results; the summary holds the instance-level comparison
of isotonic against rank-bucket calibration (paired Wilcoxon signed-rank test).

Writes results/tables/{calibration_methods,calibration_methods_instances,calibration_methods_summary}.csv
Usage: python3 16_calibration_methods.py
"""
import csv
import os
import random
from importlib import import_module
from pathlib import Path

import numpy as np
from scipy import stats as st
from scipy.optimize import minimize

import lpdp
from lpdp import (CHAIN_RELS, COVER_RELS, PLANNING_RELS, build_chain_instance, build_cover_instance, fit_calib,
                  load, plan_chain, plan_cover, set_calib, verify_edges)

TAB = Path(os.environ.get("LPDP_TABLES") or Path(__file__).resolve().parent.parent / "results" / "tables")
TAB.mkdir(parents=True, exist_ok=True)
exp = import_module("07_experiments")          # GRAPHS, D, B, sample_targets, cmp_hit_rate (same sampling as the main experiment)
K = 3
TOPK = 5            # candidates per query; set per graph in main() from the prediction file


def pava(y, w):
    """Pool-adjacent-violators: weighted isotonic regression of y (sorted by the feature); returns the fitted values."""
    stack = []
    for yi, wi in zip(y, w):
        stack.append([yi, wi, 1])
        while len(stack) > 1 and stack[-2][0] > stack[-1][0]:
            a, b = stack.pop(), stack.pop()
            stack.append([(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], a[2] + b[2]])
    return np.concatenate([np.full(n, m) for m, _, n in stack])


class Platt:
    """p = sigmoid(a * logit + b)."""

    def fit(self, z, y):
        X = np.c_[z, np.ones_like(z)]
        f = lambda ab: np.mean(np.logaddexp(0, X @ ab) - y * (X @ ab))
        self.ab = minimize(f, np.zeros(2), method="L-BFGS-B").x
        return self

    def __call__(self, z, k):
        z = np.asarray(z, float)
        return 1.0 / (1.0 + np.exp(-(self.ab[0] * z + self.ab[1])))


class Isotonic:
    """Isotonic regression of the hit indicator on the logit; constant extrapolation outside the fitted range."""

    def fit(self, z, y):
        o = np.argsort(z, kind="stable")
        self.zv, self.fv = z[o], pava(y[o], np.ones_like(y, dtype=float))
        return self

    def __call__(self, z, k):
        z = np.atleast_1d(np.asarray(z, float))
        i = np.searchsorted(self.zv, z)
        return np.where(i > 0, self.fv[np.maximum(i - 1, 0)], self.fv[0])


class RankBucket:
    """conf(rank k) = empirical hit rate of rank k on the validation candidates (Laplace-smoothed); as lpdp.fit_calib."""

    def fit(self, z, y, k):
        hits = np.bincount(k, weights=y, minlength=TOPK)
        cnt = np.bincount(k, minlength=TOPK)
        self.p = [(hits[j] + 1.0) / (cnt[j] + 2.0) if cnt[j] else 0.5 for j in range(TOPK)]
        return self

    def __call__(self, z, k):
        return np.asarray([self.p[int(ki)] for ki in np.atleast_1d(k)])


def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    e = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (p >= lo) & (p < hi) if b < bins - 1 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def candidates(preds, rels, split):
    z, k, y = [], [], []
    for q in preds["queries"]:
        if q["r"] not in rels or (q["split"] == "valid") != split:
            continue
        for ki, c in enumerate(q["cands"][:TOPK]):
            z.append(c["logit"]); k.append(ki); y.append(c["hit"])
    return np.array(z, float), np.array(k, int), np.array(y, float)


def compare_with_random(name, lp_rows, S=100):
    """Compare one deterministic variant with the 100 random-selection runs of 11_submission_supplement.py
    (random_seeds_long.csv), with the same protocol as random_seeds_summary.csv: the hit rate is compared over the
    instances whose plan of the variant contains completed edges; P values from a two-sided Monte Carlo test with
    the add-one correction and a paired Wilcoxon signed-rank test over the instances."""
    path = TAB / "random_seeds_long.csv"
    if not path.exists():
        return {}
    rnd = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["graph"] == name]
    tg = [r["target"] for r in lp_rows if r["hit"] != ""]
    lp = {r["target"]: r for r in lp_rows}
    per_seed = {s: [] for s in range(S)}
    for r in rnd:
        if int(r["seed"]) >= 0 and r["target"] in tg and r["hit"] != "":
            per_seed[int(r["seed"])].append(float(r["hit"]))
    hit_s = [sum(v) / len(v) for v in per_seed.values() if v]
    hit_lp = sum(lp[t]["hit"] for t in tg) / len(tg)
    mean = sum(hit_s) / len(hit_s)
    std = (sum((x - mean) ** 2 for x in hit_s) / (len(hit_s) - 1)) ** 0.5
    # tolerance 1e-4: the random runs are read from random_seeds_long.csv, whose hit rates are rounded to four decimals,
    # so a tie in the reported precision must count as a tie and not be decided by rounding
    ge = sum(1 for x in hit_s if x >= hit_lp - 1e-4)
    le = sum(1 for x in hit_s if x <= hit_lp + 1e-4)
    p2 = min(1.0, 2 * min((1 + ge) / (len(hit_s) + 1), (1 + le) / (len(hit_s) + 1)))
    diff, win, tie, loss = [], 0, 0, 0
    for t in tg:
        xs = [float(r["hit"]) for r in rnd if int(r["seed"]) >= 0 and r["target"] == t and r["hit"] != ""]
        if not xs:
            continue
        d = lp[t]["hit"] - sum(xs) / len(xs)
        win, tie, loss = win + (d > 1e-12), tie + (abs(d) <= 1e-12), loss + (d < -1e-12)
        if abs(d) > 1e-12:
            diff.append(d)
    pw = st.wilcoxon(diff).pvalue if len(diff) >= 10 else float("nan")
    return {"hit_rand_mean": round(mean, 4), "hit_rand_std": round(std, 4), "p_MC_two_sided": round(p2, 4),
            "win": win, "tie": tie, "loss": loss, "p_wilcoxon": round(pw, 4) if pw == pw else ""}


def write(rows, name):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(TAB / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    rows, inst = [], []
    global TOPK
    for name, kind in exp.GRAPHS:
        meta, triples, preds = load(name)
        TOPK = int(preds.get("topk", 5))           # rank buckets follow the candidate pool of the predictions
        rels = CHAIN_RELS if kind == "chain" else COVER_RELS
        pool = set(triples["train"] + triples["valid"] + triples["test"])
        obs = {(g, r) for g, rel, r in triples["train"] if rel in COVER_RELS}
        zv, kv, yv = candidates(preds, rels, True)
        zt, kt, yt = candidates(preds, rels, False)
        cals = {"raw": None, "rank-bucket": RankBucket().fit(zv, yv, kv),
                "platt": Platt().fit(zv, yv), "isotonic": Isotonic().fit(zv, yv)}
        set_calib(name, fit_calib(preds))
        assert np.allclose(cals["rank-bucket"](np.zeros(len(lpdp.CALIB[name])), np.arange(len(lpdp.CALIB[name]))),
                           lpdp.CALIB[name]), name
        targets = exp.sample_targets(triples, kind, 30)
        for cname, cal in cals.items():
            lpdp.CALIB_FN = None if cname in ("raw", "rank-bucket") else \
                (lambda n_, rank, c, f=cal: (float(np.ravel(f(c["logit"], rank))[0]), c["conf"]))
            try:
                mode = "raw" if cname == "raw" else "calib"
                if cname == "raw":
                    p_t = np.array([c["conf"] for q in preds["queries"] if q["r"] in rels and q["split"] != "valid"
                                    for c in q["cands"][:TOPK]])
                else:
                    p_t = cal(zt, kt)
                for tgt in targets:
                    if kind == "chain":
                        P, P_obs, Q, cand, _ = build_chain_instance(name, meta, triples, preds, tgt)
                        plan, edges, cmp_edges, ok, mk, Mstar = plan_chain(
                            P, P_obs, Q, cand, tgt, exp.D, exp.B, K, T=None, mode=mode)
                        R, *_ = verify_edges(edges, P_obs, pool, CHAIN_RELS)
                    else:
                        _, _, Q, cand, _ = build_cover_instance(name, meta, triples, preds, tgt)
                        plan, edges, cmp_edges, ok, mk, Mstar = plan_cover(Q, list(cand), tgt, exp.B, K, T=None, mode=mode)
                        R, *_ = verify_edges(edges, obs, pool, COVER_RELS, cover=True)
                    # confidence attached to each completed edge: the raw one for "raw", the calibrated one otherwise
                    conf = {(u, v): (cr if cname == "raw" else cc) for u, v, cc, cr in cand}
                    hit = exp.cmp_hit_rate(cmp_edges, pool, kind)
                    inst.append({"graph": name, "target": tgt, "calibrator": cname,
                                 "hit": "" if hit is None else round(hit, 4), "R": round(R, 4), "mk": mk,
                                 "n_cmp": len(cmp_edges),
                                 "expected": "" if not cmp_edges else round(sum(conf[e] for e in cmp_edges) / len(cmp_edges), 4)})
            finally:
                lpdp.CALIB_FN = None
            sub = [r for r in inst if r["graph"] == name and r["calibrator"] == cname]
            hs = [r["hit"] for r in sub if r["hit"] != ""]
            ex = [r["expected"] for r in sub if r["expected"] != ""]
            rows.append({"graph": name, "calibrator": cname, "n_valid": int(len(yv)), "n_test": int(len(yt)),
                         "ece_test": round(ece(p_t, yt), 4), "brier_test": round(float(np.mean((p_t - yt) ** 2)), 4),
                         "mean_conf_test": round(float(p_t.mean()), 4), "hit_test": round(float(yt.mean()), 4),
                         "n_instances_hit": len(hs),
                         "hit": round(float(np.mean(hs)), 4) if hs else "",
                         "R": round(float(np.mean([r["R"] for r in sub])), 4),
                         "mk": round(float(np.mean([r["mk"] for r in sub])), 2),
                         "expected": round(float(np.mean(ex)), 4) if ex else "",
                         "n_cmp": round(float(np.mean([r["n_cmp"] for r in sub])), 2)})
            rows[-1].update(compare_with_random(name, sub))
            print(f"[{name}] {cname:12s} ECE={rows[-1]['ece_test']:.4f} Brier={rows[-1]['brier_test']:.4f} "
                  f"hit={rows[-1]['hit']} R={rows[-1]['R']} expected={rows[-1]['expected']} | "
                  f"random={rows[-1].get('hit_rand_mean')} p_MC={rows[-1].get('p_MC_two_sided')} "
                  f"W/T/L={rows[-1].get('win')}/{rows[-1].get('tie')}/{rows[-1].get('loss')} "
                  f"p_W={rows[-1].get('p_wilcoxon')}", flush=True)
    write(rows, "calibration_methods.csv")
    write(inst, "calibration_methods_instances.csv")

    # ---- instance-level comparison against the rank-bucket calibrator ----
    summary = []
    key = {(r["graph"], r["target"], r["calibrator"]): r for r in inst}
    for cname in ("raw", "platt", "isotonic"):
        for scope, graphs in (("all", [g for g, _ in exp.GRAPHS]),):
            diff, win, tie, loss = [], 0, 0, 0
            for (g, t, c), r in key.items():
                if c != cname or g not in graphs:
                    continue
                b = key[(g, t, "rank-bucket")]
                if r["hit"] == "" or b["hit"] == "":
                    continue
                d = r["hit"] - b["hit"]
                if d > 1e-12:
                    win += 1
                elif d < -1e-12:
                    loss += 1
                else:
                    tie += 1
                if abs(d) > 1e-12:
                    diff.append(d)
            p = st.wilcoxon(diff).pvalue if len(diff) >= 10 else float("nan")
            summary.append({"comparison": f"{cname} vs rank-bucket", "scope": scope,
                            "n_instances": win + tie + loss, "higher": win, "equal": tie, "lower": loss,
                            "wilcoxon_p": round(p, 4) if p == p else ""})
            print(f"{cname} vs rank-bucket: higher {win}, equal {tie}, lower {loss}, Wilcoxon p={p:.4g}")
    write(summary, "calibration_methods_summary.csv")


if __name__ == "__main__":
    main()
