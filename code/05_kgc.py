#!/usr/bin/env python3
"""Lightweight knowledge graph completion engine (top-5 candidates with logits and split labels, for calibration).

Protocol (as described in the paper):
  - the training set is the observed graph (the training part of the split);
  - for every tail query (h, r, ?) in the validation and test sets, the top-5 candidates are output (logit and
    softmax confidence);
  - a candidate counts as a hit when the tail entity is in the truth pool (train + valid + test).
Models: DistMult (default), TransE and ComplEx share one training protocol (embedding dimension, optimizer,
number of negatives, loss, maximum number of epochs, early stopping on the validation MRR); only the scoring
function changes.

Writes <preds dir>/<graph>.json
  {"queries": [{"h","r","split","cands": [{"t","logit","conf","hit"}...]}]}

Usage: python3 05_kgc.py [graph ...] [--model distmult|transe|complex] [--data DIR] [--preds DIR] [--topk K]
      --data   processed data directory (default: data/processed, or the directory given by LPDP_PROC)
      --preds  output directory (default: <data>/preds for DistMult, <data>/preds_<model> for the other models)
      --topk   candidates kept per query (default 5; the file records it as "topk" and lpdp.fit_calib reads it)
"""
import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

torch.set_num_threads(min(32, os.cpu_count() or 1))   # the predictions do not depend on the number of threads

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("graphs", nargs="*")
ap.add_argument("--model", choices=["distmult", "transe", "complex"], default="distmult")
ap.add_argument("--data", default=os.environ.get("LPDP_PROC") or str(ROOT / "data/processed"))
ap.add_argument("--preds", default=None)
ap.add_argument("--lr", type=float, default=0.01, help="learning rate (default 0.01)")
ap.add_argument("--topk", type=int, default=5,
                help="candidates kept per query (default 5; larger values give a larger candidate pool for planning)")
ARGS = ap.parse_args()
PROC = Path(ARGS.data)
PREDS = Path(ARGS.preds) if ARGS.preds else PROC / ("preds" if ARGS.model == "distmult" else f"preds_{ARGS.model}")
PREDS.mkdir(parents=True, exist_ok=True)

DIM = 64
EPOCHS = 120
LR = 0.01
BATCH = 4096
NEG = 8
TOPK = ARGS.topk
SEED = 42
VALID_PATIENCE = 10
LR = ARGS.lr
GRAPHS = ["edu_dm", "edu_geo", "edu_phy", "edu_pre", "edu_course", "edu_course_tc", "onet_job", "onet_job35",
          "esco_job"]


def make_scorer(model):
    """Return (all_scores, batch_scores) for one scoring function.

    all_scores(E, R, h, r)                     scores of every entity as the tail of (h, r, ?)   -> (n_ent,)
    batch_scores(E, R, h, r, t, hn, rn, neg)   scores of the positive triples (h, r, t) and of the negative
                                               triples (hn, rn, neg) given as index tensors    -> (batch,), (batch*NEG,)
    DistMult:  <h, r, t>
    TransE:    -||h + r - t||_1
    ComplEx:   Re(<h, r, conj(t)>), with the 64 dimensions read as 32 complex numbers (real part first)
    """
    d = DIM // 2
    if model == "distmult":
        def all_scores(E, R, h, r):
            return ((E[h:h + 1] * R[r:r + 1]) @ E.t())[0]

        def batch_scores(E, R, h, r, t, hn, rn, neg):
            s_pos, s_neg = E(h) * R(r), E(hn) * R(rn)
            return (s_pos * E(t)).sum(1), (s_neg * E(neg)).sum(1)
    elif model == "transe":
        def all_scores(E, R, h, r):
            return -(E[h] + R[r] - E).abs().sum(1)

        def batch_scores(E, R, h, r, t, hn, rn, neg):
            return -(E(h) + R(r) - E(t)).abs().sum(1), -(E(hn) + R(rn) - E(neg)).abs().sum(1)
    elif model == "complex":
        def parts(x, y):
            return x[..., :d] * y[..., :d] - x[..., d:] * y[..., d:], x[..., :d] * y[..., d:] + x[..., d:] * y[..., :d]

        def all_scores(E, R, h, r):
            re, im = parts(E[h], R[r])
            return re @ E[:, :d].t() + im @ E[:, d:].t()

        def batch_scores(E, R, h, r, t, hn, rn, neg):
            re, im = parts(E(h), R(r))
            pos = (re * E(t)[:, :d] + im * E(t)[:, d:]).sum(1)
            re, im = parts(E(hn), R(rn))
            neg_s = (re * E(neg)[:, :d] + im * E(neg)[:, d:]).sum(1)
            return pos, neg_s
    else:
        raise ValueError(model)
    return all_scores, batch_scores


def load_graph(name):
    with open(PROC / "graphs_meta.json") as f:
        m = json.load(f)[name]
    triples = []
    for split in ["train", "valid", "test"]:
        with open(PROC / f"splits/{name}/{split}.tsv") as f:
            for line in f:
                h, r, t = line.rstrip("\n").split("\t")
                triples.append((m["ent2id"][h], m["rel2id"][r], m["ent2id"][t]))
    n_train = m["train"]
    train = triples[:n_train]
    valid = triples[n_train:n_train + m["valid"]]
    test = triples[n_train + m["valid"]:]
    return m, train, valid, test


def train_model(model, m, train, valid):
    all_scores, batch_scores = make_scorer(model)
    n_ent, n_rel = m["entities"], m["relations"]
    torch.manual_seed(SEED)
    E = torch.nn.Embedding(n_ent, DIM)
    R = torch.nn.Embedding(n_rel, DIM)
    torch.nn.init.xavier_uniform_(E.weight)
    torch.nn.init.xavier_uniform_(R.weight)
    opt = torch.optim.Adagrad(list(E.parameters()) + list(R.parameters()), lr=LR)
    train_t = torch.tensor(train, dtype=torch.long)
    tail_true = {}
    for h, r, t in train:
        tail_true.setdefault((h, r), set()).add(t)

    def mrr(queries):
        rr = 0.0
        with torch.no_grad():
            for h, r, t in queries:
                scores = all_scores(E.weight, R.weight, h, r)
                flt = tail_true.get((h, r), set()) - {t}
                if flt:
                    scores[sorted(flt)] = -1e9
                rank = (scores > scores[t]).sum().item() + 1
                rr += 1.0 / rank
        return rr / len(queries)

    best_mrr, best_state, patience = -1.0, None, 0
    idx = torch.randperm(len(train_t))
    for epoch in range(EPOCHS):
        E.train(); R.train()
        for b in range(0, len(idx), BATCH):
            batch = train_t[idx[b:b + BATCH]]
            h, r, t = batch[:, 0], batch[:, 1], batch[:, 2]
            neg = torch.randint(0, n_ent, (len(batch) * NEG,))
            hn = h.repeat_interleave(NEG)
            rn = r.repeat_interleave(NEG)
            pos, neg_s = batch_scores(E, R, h, r, t, hn, rn, neg)
            loss = F.softplus(-pos).mean() + F.softplus(neg_s).mean() * (len(batch) / len(hn))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 5 == 0:
            v = mrr(valid[:400])
            if v > best_mrr:
                best_mrr = v
                best_state = {"E": E.weight.detach().clone(), "R": R.weight.detach().clone()}
                patience = 0
            else:
                patience += 1
                if patience >= VALID_PATIENCE:
                    break
    if best_state is None:
        best_state = {"E": E.weight.detach(), "R": R.weight.detach()}
    return best_state, best_mrr, all_scores


def main(name, model):
    m, train, valid, test = load_graph(name)
    print(f"[{name}] model={model} lr={LR} entities={m['entities']} rels={m['relations']} train={len(train)} "
          f"valid={len(valid)} test={len(test)}", flush=True)
    state, best_mrr, all_scores = train_model(model, m, train, valid)
    print(f"[{name}] best valid MRR={best_mrr:.4f}", flush=True)
    true_pool = {(h, r, t) for h, r, t in train + valid + test}
    id2ent = {i: e for e, i in m["ent2id"].items()}
    id2rel = {i: r for r, i in m["rel2id"].items()}
    E, R = state["E"], state["R"]
    qout = []
    hits = 0
    n_queries = 0
    with torch.no_grad():
        for (h, r, t_true), split in [(q, "valid") for q in valid] + [(q, "test") for q in test]:
            scores = all_scores(E, R, h, r)
            topv, topi = scores.topk(min(TOPK, scores.numel()))
            conf = torch.softmax(scores / math.sqrt(DIM), dim=0)
            cands = []
            hit_top1 = 0
            for k in range(len(topi)):
                t = int(topi[k])
                hit = int(any((h, r, x) in true_pool for x in (t,)))
                cands.append({"t": id2ent[t], "logit": float(topv[k]), "conf": float(conf[t]), "hit": hit})
                if k == 0:
                    hit_top1 = hit
            hits += hit_top1
            n_queries += 1
            qout.append({"h": id2ent[h], "r": id2rel[r], "split": split, "cands": cands})
    rate = hits / n_queries
    print(f"[{name}] top-1 hit rate (valid+test) = {rate:.4f} ({hits}/{n_queries})", flush=True)
    with open(PREDS / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump({"model": model, "topk": TOPK, "hit_rate": rate, "queries": qout}, f, ensure_ascii=False)
    return rate


if __name__ == "__main__":
    for n in ARGS.graphs or GRAPHS:
        main(n, ARGS.model)
