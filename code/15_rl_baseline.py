#!/usr/bin/env python3
"""Reinforcement-learning selection baseline (REINFORCE policy gradient).

End-to-end GNN/RL learning-path recommenders need learner interaction data to train the knowledge state and the
reward model; the public prerequisite data sets used here (UIUC-CPL, AL-CPL, O*NET, ESCO) do not contain such data,
so applying them directly would give a straw-man comparison. A comparable alternative is to cast the selection
sub-problem of this work as a sequential decision problem and train a reinforcement-learning agent, which is then
compared with LPDP, GA and ACO under the same solution space, the same objective, the same scheduler and the same
verification channel:

  State     feature vector of each candidate edge (calibrated confidence, raw confidence, rank, already selected,
            currently feasible, fraction of the steps done)
  Action    select one of the currently feasible candidates (not selected, no cycle with the observed graph or with
            the selected edges)
  Reward    terminal reward = sum of the calibrated confidences of the selected completed edges (the same objective
            as Proposition 3, GA/ACO and the ILP)
  Policy    softmax over per-candidate scores (a two-layer MLP with shared parameters; forward and backward passes
            written in numpy)
  Training  REINFORCE (update at every time step within an episode, running-average baseline), 10 000 episodes =
            10 000 solution constructions, the same budget as GA/ACO; evaluation with a greedy rollout (argmax)

Usage: python3 15_rl_baseline.py main [processes] | summary
Writes results/tables/rl_{detail,summary,timing}.csv"""
import csv
import importlib.util
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("mh", HERE / "09_metaheuristic.py")
mh = importlib.util.module_from_spec(spec)
sys.modules["mh"] = mh                    # multiprocessing dispatch refers to functions by module name, so register it first
spec.loader.exec_module(mh)

TAB = mh.TAB
GRAPHS = mh.GRAPHS
B = mh.B
EPISODES = mh.POP * mh.GENS               # 10 000 solution constructions, the same budget as GA/ACO
SEEDS = mh.SEEDS                          # 5 training seeds
HID = 16                                  # hidden width
LR = 0.05                                 # learning rate
BASE_ALPHA = 0.9                          # running-average coefficient of the reward baseline


def _feasible_mask(inst, sel_mask, sel_edges):
    """Currently feasible candidates: not selected, no cycle with the observed graph (bc already contains this), and no cycle in combination with the selected edges."""
    m = len(inst["cc"])
    feas = (~inst["bc"]) & (~sel_mask)
    for j in np.flatnonzero(feas):
        if inst["oracle"].creates_cycle(inst["eu"][j], inst["ev"][j], sel_edges):
            feas[j] = False
    return feas


class Policy:
    """Two-layer MLP with shared parameters: candidate-edge features -> score. REINFORCE on top of a softmax."""

    def __init__(self, m, rng):
        self.W1 = rng.normal(0, 0.5, (6, HID))
        self.b1 = np.zeros(HID)
        self.W2 = rng.normal(0, 0.5, (HID, 1))
        self.b2 = np.zeros(1)
        self.rng = rng

    def forward(self, X):
        pre = X @ self.W1 + self.b1
        h = np.tanh(pre)
        z = (h @ self.W2 + self.b2).ravel()
        return pre, h, z

    def act(self, X, feas, greedy=False):
        pre, h, z = self.forward(X)
        z = np.where(feas, z, -1e9)
        z = z - z[feas].max()
        p = np.exp(z)
        p /= p.sum()
        a = int(np.argmax(p)) if greedy else int(self.rng.choice(len(p), p=p))
        return a, (pre, h, p)

    def update(self, X, cache, a, adv):
        """REINFORCE ascent step: grad log pi(a) = grad z_a - sum_i p_i grad z_i (p of the infeasible actions is already 0)."""
        pre, h, p = cache
        dz = -p
        dz[a] += 1.0
        dz *= adv                                   # gradient ascent
        gW2 = h.T @ dz[:, None]                      # (HID,1)
        gb2 = dz.sum()                                # b2 broadcasts over the m logits, so the gradients are summed
        dh = (dz[:, None] @ self.W2.T) * (1.0 - h * h)  # (m,HID)
        gW1 = X.T @ dh                                # (6,HID)
        gb1 = dh.sum(0)                               # (HID,)
        self.W2 += LR * gW2
        self.b2 += LR * gb2
        self.W1 += LR * gW1
        self.b1 += LR * gb1


_RAW_OF = None


def _features(inst, sel_mask, feas, step):
    """The candidates are already sorted by descending calibrated confidence (mh.prepare); the raw confidence is aligned
    by (u, v) to avoid a mismatch with the unfiltered cand list. _RAW_OF caches the mapping of the current instance."""
    global _RAW_OF
    m = max(len(inst["cc"]), 1)
    rank = np.arange(len(inst["cc"])) / m
    if _RAW_OF is None or _RAW_OF[0] is not inst:
        _RAW_OF = (inst, {(c[0], c[1]): c[3] for c in inst["cand"]})
    raw = np.minimum(np.array([_RAW_OF[1][(inst["eu"][j], inst["ev"][j])] for j in range(len(inst["cc"]))]) * 5.0, 1.0)
    step_col = np.full(len(inst["cc"]), step / max(B, 1))
    return np.column_stack([inst["cc"], raw, rank, sel_mask.astype(float), feas.astype(float), step_col])


def rollout(inst, policy, greedy):
    """One episode: select at most B feasible edges in turn; return (selected indices, terminal reward)."""
    m = len(inst["cc"])
    sel_mask = np.zeros(m, dtype=bool)
    sel_edges, S = [], []
    if m == 0:
        return S, 0.0
    for step in range(B):
        feas = _feasible_mask(inst, sel_mask, sel_edges)
        if not feas.any():
            break
        X = _features(inst, sel_mask, feas, step)
        a = policy.act(X, feas, greedy=greedy)[0]
        sel_mask[a] = True
        sel_edges.append((inst["eu"][a], inst["ev"][a]))
        S.append(a)
    return S, float(inst["cc"][S].sum()) if S else 0.0


def run_rl_train(inst, seed, episodes=EPISODES):
    """Training (update with the terminal advantage at the end of each episode) + greedy evaluation. Returns (selected indices, objective, time in ms)."""
    rng = np.random.default_rng(seed)
    m = len(inst["cc"])
    policy = Policy(m, rng)
    if m == 0:
        return [], 0.0, 0.0
    base = None
    t0 = time.perf_counter()
    for _ in range(episodes):
        sel_mask = np.zeros(m, dtype=bool)
        sel_edges, S, caches = [], [], []
        for step in range(B):
            feas = _feasible_mask(inst, sel_mask, sel_edges)
            if not feas.any():
                break
            X = _features(inst, sel_mask, feas, step)
            a, cache = policy.act(X, feas)
            caches.append((X, cache, a))
            sel_mask[a] = True
            sel_edges.append((inst["eu"][a], inst["ev"][a]))
            S.append(a)
        G = float(inst["cc"][S].sum()) if S else 0.0
        base = G if base is None else BASE_ALPHA * base + (1 - BASE_ALPHA) * G
        adv = G - base
        for X, cache, a in caches:
            policy.update(X, cache, a, adv)
    S, obj = rollout(inst, policy, greedy=True)
    return S, obj, (time.perf_counter() - t0) * 1000.0


def job(args):
    """One instance: LPDP + RL (5 training seeds) + 5x budget (seed 0). Same protocol as mh.job."""
    name, kind, tgt = args
    meta, triples, preds = mh._load(name)
    inst = mh.prepare(name, meta, triples, preds, tgt, kind)
    conf_of = {(c[0], c[1]): c[2] for c in inst["cand"]}

    t0 = time.perf_counter()
    plan, edges, cmp_edges, ok, mk, Mstar = mh.plan_with(inst, tgt)
    t_plan = (time.perf_counter() - t0) * 1000.0
    R, n_obs, n_cmp, n_ok = mh.metrics(inst, triples, edges)
    obj_lpdp = sum(conf_of[e] for e in cmp_edges)
    conf_ilp = mh.ilp_objective(inst, tgt, Mstar)
    base = dict(graph=name, kind=kind, target=tgt,
                conf_ilp="" if conf_ilp is None else round(conf_ilp, 6))

    def row(method, seed, budget, obj, obj_s, R, n_cmp, n_ok, mk, t_s, t_p):
        return dict(base, budget=budget, method=method, seed=seed, obj=round(obj, 6),
                    obj_search=round(obj_s, 6), R=round(R, 4),
                    hit=(round(n_ok / n_cmp, 4) if n_cmp else ""), mk=mk, n_cmp=n_cmp,
                    t_search_ms=round(t_s, 2), t_plan_ms=round(t_p, 3))

    rows = [row("LPDP", 0, 0, obj_lpdp, obj_lpdp, R, n_cmp, n_ok, mk, 0.0, t_plan)]
    for seed in range(SEEDS):
        S, obj_s, t_s = run_rl_train(inst, seed)
        t0 = time.perf_counter()
        plan, edges, cmp_edges, ok, mk, Mstar = mh.plan_with(inst, tgt, mh.chosen_of(inst, S))
        R, n_obs, n_cmp, n_ok = mh.metrics(inst, triples, edges)
        rows.append(row("RL", seed, EPISODES, sum(conf_of[e] for e in cmp_edges), obj_s, R,
                        n_cmp, n_ok, mk, t_s, (time.perf_counter() - t0) * 1000.0))
    S, obj_s, t_s = run_rl_train(inst, 0, episodes=EPISODES * 5)
    plan, edges, cmp_edges, ok, mk, Mstar = mh.plan_with(inst, tgt, mh.chosen_of(inst, S))
    R, n_obs, n_cmp, n_ok = mh.metrics(inst, triples, edges)
    rows.append(row("RL", 0, EPISODES * 5, sum(conf_of[e] for e in cmp_edges), obj_s, R,
                    n_cmp, n_ok, mk, t_s, 0.0))
    return rows


def jobs_for(m=30):
    out = []
    for name, kind in GRAPHS:
        _, triples, _ = mh._load(name)
        for tgt in mh.sample_targets(triples, kind, m):
            out.append((name, kind, tgt))
    return out


def summarize(rows=None):
    if rows is None:
        rows = list(csv.DictReader(open(TAB / "rl_detail.csv", encoding="utf-8")))
    rows = mh._num(rows)
    lp = {(r["graph"], r["target"]): r for r in rows if r["budget"] == 0}
    main = [r for r in rows if r["budget"] == EPISODES]
    x5 = [r for r in rows if r["budget"] == EPISODES * 5]
    f = lambda x: "  -  " if x == "" else f"{x:.3f}"
    print("Graph           Method  Objective  (seed std)  Reliab.  Hit     Semest.  Train/ms   Equal  Better  Worse")
    out = []
    for g, _ in GRAPHS:
        tg = [t for (gg, t) in lp if gg == g]
        for mth in ("LPDP", "RL"):
            rs = [lp[(g, t)] for t in tg] if mth == "LPDP" else [r for r in main if r["graph"] == g]
            t = np.mean([r["t_search_ms"] + r["t_plan_ms"] for r in rs])
            eq = bt = ws = ""
            if mth != "LPDP":
                d = [r["obj"] - lp[(g, r["target"])]["obj"] for r in rs]
                eq, bt, ws = (float(np.mean(np.array(d) >= -1e-6)), float(np.mean(np.array(d) > 1e-6)),
                              float(np.mean(np.array(d) < -1e-6)))
            hit = [r["hit"] for r in rs if r["hit"] == r["hit"]]
            out.append(dict(graph=g, method=mth, runs=len(rs), instances=len(tg),
                            obj=round(float(np.mean([r["obj"] for r in rs])), 4),
                            obj_std=round(float(np.std([r["obj"] for r in rs])), 4),
                            R=round(float(np.mean([r["R"] for r in rs])), 3),
                            hit=round(float(np.mean(hit)), 3) if hit else "",
                            mk=round(float(np.mean([r["mk"] for r in rs])), 2),
                            ms=round(float(t), 2),
                            eq="" if eq == "" else round(eq, 3),
                            better="" if bt == "" else round(bt, 3),
                            worse="" if ws == "" else round(ws, 3)))
            print(f"{g:<15} {mth:<4} {out[-1]['obj']:>9.4f}  ({out[-1]['obj_std']:.4f})   "
                  f"{out[-1]['R']:>7.3f}  {f(out[-1]['hit']):>6}  {out[-1]['mk']:>6.2f}  {out[-1]['ms']:>10.1f}  "
                  f"{f(eq):>5} {f(bt):>5} {f(ws):>5}")
    mh._write(out, TAB / "rl_summary.csv")
    a = {(r["graph"], r["target"]): r for r in main if r["seed"] == 0}
    imp = [r["obj"] - a[(r["graph"], r["target"])]["obj"] for r in x5]
    print(f"\n[5x budget] instances with an improved objective, 50 000 episodes versus 10 000: {sum(x > 1e-6 for x in imp)}/{len(imp)}"
          f"; mean change {np.mean(imp):+.6f}")
    key = {k: r["conf_ilp"] for k, r in lp.items() if r["conf_ilp"] is not None and r["n_cmp"] > 0}
    for mth in ("LPDP", "RL"):
        src = list(lp.values()) if mth == "LPDP" else main
        gaps = [(key[(r["graph"], r["target"])] - r["obj"]) / key[(r["graph"], r["target"])]
                for r in src if r["method"] == mth and (r["graph"], r["target"]) in key]
        print(f"[ILP] {mth:<4} share reaching the exact optimum: {float(np.mean(np.array(gaps) <= 1e-6)):.3f}"
              f"; mean gap {float(np.mean(gaps)) * 100:.2f}%; max {float(np.max(gaps)) * 100:.2f}%")


def _time_job(args):
    """Timing of one instance (same protocol as 09_metaheuristic._time_job: 8 processes, seed 0, total time = training + the same planner run with the selected edges)."""
    name, kind, tgt = args
    meta, triples, preds = mh._load(name)
    inst = mh.prepare(name, meta, triples, preds, tgt, kind)
    out = []
    t0 = time.perf_counter()
    mh.plan_with(inst, tgt)
    out.append(dict(graph=name, target=tgt, method="LPDP", ms=(time.perf_counter() - t0) * 1000.0))
    t0 = time.perf_counter()
    S, _, _ = run_rl_train(inst, 0)
    mh.plan_with(inst, tgt, mh.chosen_of(inst, S))
    out.append(dict(graph=name, target=tgt, method="RL", ms=(time.perf_counter() - t0) * 1000.0))
    return out


def cmd_time(nproc=8):
    from multiprocessing import Pool
    rows = []
    with Pool(nproc) as pool:
        for r in pool.imap_unordered(_time_job, jobs_for()):
            rows.extend(r)
    mh._write([dict(r, ms=round(r["ms"], 3)) for r in rows], TAB / "rl_timing.csv")
    print("Graph            n      LPDP/ms     RL/ms   RL/LPDP")
    for g, _ in GRAPHS:
        m = {mth: np.mean([r["ms"] for r in rows if r["graph"] == g and r["method"] == mth])
             for mth in ("LPDP", "RL")}
        print(f"{g:<15} {sum(1 for r in rows if r['graph'] == g and r['method'] == 'LPDP'):>3}  "
              f"{m['LPDP']:>9.3f}  {m['RL']:>8.1f}   {m['RL'] / m['LPDP']:>7.0f}x")


def smoke():
    """Smoke test on one instance: the training curve should raise the objective to the value of the LPDP greedy solution."""
    name, kind = "edu_course", "chain"
    meta, triples, preds = mh._load(name)
    tgt = mh.sample_targets(triples, kind, 3)[0]
    inst = mh.prepare(name, meta, triples, preds, tgt, kind)
    S_lp = mh.greedy_decode(range(len(inst["cc"])), inst["eu"], inst["ev"], inst["bc"], inst["oracle"], B)
    obj_lp = float(inst["cc"][S_lp].sum())
    print(f"{name}/{tgt}: {len(inst['cc'])} candidates, LPDP objective {obj_lp:.4f}")
    for seed in range(3):
        S, obj, ms = run_rl_train(inst, seed, episodes=2000)
        print(f"  seed {seed}: objective {obj:.4f} (diff {obj - obj_lp:+.4f}), {ms:.0f} ms, selected {sorted(S)}")
    S, obj, ms = run_rl_train(inst, 0, episodes=EPISODES)
    print(f"  10k episodes, seed 0: objective {obj:.4f} (diff {obj - obj_lp:+.4f}), {ms:.0f} ms")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if cmd == "smoke":
        smoke()
    elif cmd == "time":
        cmd_time(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    elif cmd == "main":
        from multiprocessing import Pool
        rows = []
        jobs = jobs_for()
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 12) as pool:
            for i, r in enumerate(pool.imap_unordered(job, jobs)):
                rows.extend(r)
                if (i + 1) % 30 == 0:
                    print(f"  progress {i + 1}/{len(jobs)}", flush=True)
        mh._write(rows, TAB / "rl_detail.csv")
        summarize(rows)
    else:
        summarize()
