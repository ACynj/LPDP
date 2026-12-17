#!/usr/bin/env python3
"""Build the education and occupation knowledge graph family and generate the split (seed 42).

By default the triples are split 8:1:1 into training, validation and test sets. A low-resource split is obtained
with --train-frac 0.5 --valid-frac 0.25 --out data/processed_lr50 (50% training, 25% validation, 25% test).

Writes:
  data/processed/graphs/<name>.tsv        # triples (h, rel, t)
  data/processed/splits/<name>/{train,valid,test}.tsv
  data/processed/graphs_meta.json         # statistics

Edge direction convention: in a triple (h, rel, t), t is the prerequisite / required element of h, i.e. the
query (h, rel, ?) answers "what does h require"; the planning stage reverses prerequisite edges into DAG edges
(t -> h).

Graphs:
  edu_dm / edu_geo / edu_phy / edu_pre   AL-CPL concept prerequisite graphs of four domains (requiresConcept)
  edu_course                             merged UIUC-CPL + AL-CPL course graph (4 relations)
  edu_course_tc                          variant of edu_course with the transitive closure of the prerequisites
  onet_job / onet_job35                  O*NET 30.0 (importance >= 4.0 / >= 3.5)
  esco_job                               ESCO mirror data (4 relations)"""
import argparse
import csv
import json
import random
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw"
ap = argparse.ArgumentParser()
ap.add_argument("--train-frac", type=float, default=0.8, help="fraction of triples used for training")
ap.add_argument("--valid-frac", type=float, default=0.1,
                help="fraction of triples used for validation (the remaining triples form the test set)")
ap.add_argument("--out", default=str(ROOT / "data/processed"), help="output directory")
ap.add_argument("--strict", action="store_true",
                help="leakage-controlled holdout: every validation and test triple that the training graph of the "
                     "random split already implies (a reversed edge of the same relation, or a two-hop path of the "
                     "same relation) is moved to the training set")
ARGS = ap.parse_args()
OUT = Path(ARGS.out)
OUT.mkdir(parents=True, exist_ok=True)
GDIR = OUT / "graphs"
SDIR = OUT / "splits"
GDIR.mkdir(exist_ok=True)
SDIR.mkdir(exist_ok=True)

SEED = 42
graphs = {}


def add(name, triples, rels=None):
    triples = sorted(set(triples))
    graphs[name] = {"triples": triples, "rels": rels or sorted({r for _, r, _ in triples})}


# ---------------- 1) Four AL-CPL domains ----------------
AL = {"data_mining": "edu_dm", "geometry": "edu_geo", "physics": "edu_phy", "precalculus": "edu_pre"}
al_pairs = {}
for dom, gname in AL.items():
    pairs = []
    with open(RAW / f"al-cpl/data/{dom}.preqs", newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0].strip():
                pairs.append((row[0].strip(), row[1].strip()))
    al_pairs[dom] = pairs
    add(gname, [(a, "requiresConcept", b) for a, b in pairs])

# ---------------- 2) EduCourse ----------------
courses = {}
with open(RAW / "uiuc-cpl/cs_courses.csv", newline="", encoding="utf-8") as f:
    for row in csv.reader(f):
        if row:
            courses[row[0].strip().strip('"')] = row[1]
uiuc_edges = []
with open(RAW / "uiuc-cpl/cs_edges.csv", newline="", encoding="utf-8") as f:
    for row in csv.reader(f):
        if len(row) >= 2 and row[0].strip():
            uiuc_edges.append((row[0].strip().strip('"'), row[1].strip().strip('"')))  # (target, prereq)
uiuc_pairs = []
with open(RAW / "uiuc-cpl/cs_preqs.csv", newline="", encoding="utf-8") as f:
    for row in csv.reader(f):
        if len(row) >= 2 and row[0].strip():
            uiuc_pairs.append((row[0].strip().strip('"'), row[1].strip().strip('"')))
uiuc_concepts = {x for p in uiuc_pairs for x in p}
al_all = [p for ps in al_pairs.values() for p in ps]
al_concepts = {x for p in al_all for x in p}

reqs_course = [(a, "requiresCourse", b) for a, b in uiuc_edges]
reqc = [(a, "requiresConcept", b) for a, b in sorted(set(uiuc_pairs) | set(al_all))]
offered = [(c, "offeredBy", c.split("_")[0]) for c in courses]
indom = [(c, "inDomain", {"data_mining": "DataMining", "geometry": "Geometry",
                          "physics": "Physics", "precalculus": "Precalculus"}[dom])
         for dom, ps in al_pairs.items() for p in ps for c in p]
indom += [(c, "inDomain", "CS") for c in uiuc_concepts]
add("edu_course", reqs_course + reqc + offered + indom)

# Transitive-closure variant: take the closure of the course/concept prerequisite relations; the added edges are merged into requiresConcept
def tc_edges():
    prereq = [(b, a) for a, b in uiuc_edges] + [(b, a) for a, b in set(uiuc_pairs) | set(al_all)]
    from collections import defaultdict, deque
    adj = defaultdict(set)
    nodes = set()
    for u, v in prereq:
        adj[u].add(v)
        nodes |= {u, v}
    new = []
    for s in nodes:
        seen = set(adj[s])
        dq = deque(adj[s])
        while dq:
            u = dq.popleft()
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    dq.append(w)
        for t in seen:
            if (s, t) not in set(prereq) and s != t:
                new.append((t, "requiresConcept", s))
    return new

tc_new = tc_edges()
add("edu_course_tc", graphs["edu_course"]["triples"] + tc_new)
print(f"edu_course_tc: added {len(tc_new)} transitive prerequisite edges")

# ---------------- 3) OnetJob ----------------
def onet_read(fname):
    with open(RAW / f"onet/db_30_0_text/{fname}", newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def build_onet(threshold, name):
    req = []
    for rel, fname in [("requiresSkill", "Skills.txt"), ("requiresKnowledge", "Knowledge.txt"),
                       ("requiresAbility", "Abilities.txt")]:
        for r in onet_read(fname):
            if r.get("Scale ID") == "IM" and float(r["Data Value"]) >= threshold:
                req.append((r["O*NET-SOC Code"], rel, r["Element ID"]))
    ref = {r["Element ID"]: r["Element Name"] for r in onet_read("Content Model Reference.txt")}
    elems = {t for _, _, t in req}
    def top_domain(eid):
        parts = eid.split(".")
        d = parts[0]
        return ref.get(d, d)
    indom = [(e, "inElementGroup", top_domain(e)) for e in elems]
    related = [(r["O*NET-SOC Code"], "relatedOccupation", r["Related O*NET-SOC Code"])
               for r in onet_read("Related Occupations.txt") if r["Relatedness Tier"] == "Primary-Short"]
    zone = [(r["O*NET-SOC Code"], "hasJobZone", f"Zone{r['Job Zone']}")
            for r in onet_read("Job Zones.txt")]
    add(name, req + indom + related + zone)


build_onet(4.0, "onet_job")
build_onet(3.5, "onet_job35")

# ---------------- 4) EscoJob ----------------
def esco_read(fname):
    with open(RAW / f"esco/{fname}", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


occ = esco_read("occupations_en.csv")
rel = esco_read("occupationSkillRelations_en.csv")
pil = esco_read("broaderRelationsSkillPillar_en.csv")

ess_skill = [(r["occupationUri"], "requiresEssentialSkill", r["skillUri"])
             for r in rel if r["relationType"] == "essential" and r["skillType"] == "skill/competence"]
ess_know = [(r["occupationUri"], "requiresEssentialKnowledge", r["skillUri"])
            for r in rel if r["relationType"] == "essential" and r["skillType"] == "knowledge"]
used_skills = {t for _, _, t in ess_skill + ess_know}
broader = [(r["conceptUri"], "broaderSkill", r["broaderUri"])
           for r in pil
           if r["conceptType"] == "KnowledgeSkillCompetence" and r["broaderType"] == "SkillGroup"
           and r["conceptUri"] in used_skills]
isco = [(o["conceptUri"], "inIscoGroup", f"ISCO{o['iscoGroup']}") for o in occ]
add("esco_job", ess_skill + ess_know + broader + isco)

# ---------------- 5) Save and split ----------------
meta = {}
for name, g in graphs.items():
    triples = g["triples"]
    ents = sorted({x for t in triples for x in (t[0], t[2])})
    ent2id = {e: i for i, e in enumerate(ents)}
    rel2id = {r: i for i, r in enumerate(g["rels"])}
    with open(GDIR / f"{name}.tsv", "w", encoding="utf-8") as f:
        for h, r, t in triples:
            f.write(f"{h}\t{r}\t{t}\n")
    rng = random.Random(SEED)
    idx = list(range(len(triples)))
    rng.shuffle(idx)
    n = len(idx)
    n_train, n_valid = int(n * ARGS.train_frac), int(n * ARGS.valid_frac)
    parts = {"train": idx[:n_train], "valid": idx[n_train:n_train + n_valid], "test": idx[n_train + n_valid:]}
    moved = {}
    if ARGS.strict:
        # Leakage control (one pass, judged on the training graph of the random split): a held-out triple is
        # "implied" when its reverse is observed or when an observed two-hop path of the same relation connects its
        # endpoints; implied triples are observed rather than held out, so that the remaining holdout contains only
        # prerequisite and requirement relations that the observed graph does not already entail.
        from collections import defaultdict
        train_set = {triples[i] for i in parts["train"]}
        succ = defaultdict(set)
        for i in parts["train"]:
            h, r, t = triples[i]
            succ[(h, r)].add(t)

        def implied(tr):
            h, r, t = tr
            if (t, r, h) in train_set:
                return True
            return any(t in succ.get((x, r), ()) for x in succ.get((h, r), ()))

        for split in ("valid", "test"):
            keep = []
            for i in parts[split]:
                if implied(triples[i]):
                    parts["train"].append(i)
                else:
                    keep.append(i)
            moved[split] = len(parts[split]) - len(keep)
            parts[split] = keep
    sdir = SDIR / name
    sdir.mkdir(exist_ok=True)
    for split, ids in parts.items():
        with open(sdir / f"{split}.tsv", "w", encoding="utf-8") as f:
            for i in ids:
                h, r, t = triples[i]
                f.write(f"{h}\t{r}\t{t}\n")
    meta[name] = {"entities": len(ents), "relations": len(g["rels"]),
                  "triples": n, "train": len(parts["train"]), "valid": len(parts["valid"]), "test": len(parts["test"]),
                  "implied_moved": moved, "ent2id": ent2id, "rel2id": rel2id}

with open(OUT / "graphs_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=1)

print("\n=== Graph statistics ===")
for name, m in meta.items():
    print(f"{name:15s} entities={m['entities']:6d} rels={m['relations']:2d} "
          f"triples={m['triples']:6d} train={m['train']} valid={m['valid']} test={m['test']}")
