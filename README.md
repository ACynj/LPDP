# LPDP: confidence-aware learning path planning on knowledge graphs

This repository holds the code, the derived data and the result tables of the article below (the Supplementary Data of the article). Original third-party data files are not included; section 3 lists where to get them.

**Article:** Confidence-aware dynamic programming yields reliable learning paths on open-evolving knowledge graphs under semester capacity constraints

**Authors:** Ling Zhu, Nengjie You, [third author to be confirmed], Guangyu Liu

This archive contains the source code of the method (LPDP), of every baseline and of the robustness experiments, the derived data on which all experiments run, and the result tables from which the values reported in the article and in its Supplementary Tables were computed.

## 1. Contents

```
LPDP-SupplementaryData/
├── README.md
├── code/                         Python source (section 3)
├── data/processed/               derived data of the main experiments (section 2)
│   ├── graphs/<graph>.tsv              triples (head, relation, tail) of the nine knowledge graphs
│   ├── splits/<graph>/{train,valid,test}.tsv   8:1:1 random splits (seed 42)
│   ├── preds/<graph>.json             top-5 candidates of DistMult (learning rate 0.01) for every
│   │                                  validation and test query, with logit, softmax score and hit label
│   ├── preds_transe/, preds_complex/, preds_distmult_lr01/   the same for TransE, ComplEx and
│   │                                  DistMult with learning rate 0.1
│   ├── preds_top20/                   the 20 highest-scoring candidates of DistMult (main setting) for the
│   │                                  larger-candidate-pool experiment (Supplementary Table S11); the pool of
│   │                                  10 candidates is the first ten of them (`05_kgc.py --topk 10` writes
│   │                                  `preds_top10/`, which is not included because it is identical to that prefix)
│   └── graphs_meta.json               entity, relation and triple counts of every graph
├── results/tables/               result tables (section 4); one sub-directory per experiment variant

LPDP-SupplementaryData-variants.zip (second archive, because one file must not exceed 50 MB):
└── data/
    ├── processed_lr50/           the low-resource split (training/validation/test = 5:2.5:2.5) with its
    │   └── graphs/, splits/, preds/, graphs_meta.json   own splits and DistMult predictions
    └── processed_strict/         the leakage-controlled split (validation and test triples implied by the
        └── graphs/, splits/, preds/, graphs_meta.json   training graph moved to the training set); graphs_meta.json
                                                         records the moved counts under 'implied_moved'
```

Graph names used in the files and in the article:

| File name | Article |
|---|---|
| `edu_dm` | EduDM |
| `edu_geo` | EduGeo |
| `edu_phy` | EduPhy |
| `edu_pre` | EduPre |
| `edu_course` | EduCourse |
| `edu_course_tc` | EduCourseTC |
| `onet_job` | OnetJob |
| `onet_job35` | OnetJob35 |
| `esco_job` | EscoJob |

Edge convention: a triple (h, r, t) states that t is a prerequisite (or a required element) of h; the query (h, r, ?) therefore asks what h requires. In a plan, prerequisite edges are reversed to give the directed acyclic graph t → h.

## 2. Derived data (`data/`)

These files are the output of steps 1 and 2 below and are the input of all other steps. They are included so that every experiment can be rerun without the original data files and without retraining the completion models. Retraining a model reproduces its prediction file exactly on the hardware described below (the number of threads is fixed in `05_kgc.py`).

## 3. Code (`code/`)

All scripts locate their inputs and outputs relative to their own position (`../data/processed`, `../results/tables`), so they can be run from any working directory. Three environment variables redirect these paths for the robustness experiments (see `lpdp.py`): `LPDP_PROC` (data directory), `LPDP_PREDS` (prediction directory) and `LPDP_TABLES` (output directory of the result tables). Parallelism uses the `multiprocessing` module of the standard library; the results do not depend on the number of processes.

| File | Purpose |
|---|---|
| `lpdp.py` | The planner. Problem formulation, topological layering, feasibility condition, confidence-aware selection of completed edges, acyclic candidate filter, semester-by-semester scheduling, failure recovery, incremental replanning, the integer-linear-programming formulation of the selection sub-problem, calibration and the graph loaders. |
| `04_build_all.py` | Builds the nine knowledge graphs from the original data files and writes the random splits and the statistics; default 8:1:1, `--train-frac 0.5 --valid-frac 0.25 --out data/processed_lr50` for the low-resource split. |
| `05_kgc.py` | Trains a completion model (`--model distmult`, `transe` or `complex`, with `--lr`) on the training part of each graph and writes the top-5 candidates of every validation and test query. |
| `07_experiments.py` | Main experiment (`main`), failure recovery (`recovery`), incremental replanning, comparison with the exact (ILP) solution and the scaling experiment. |
| `08_experiments_supplement.py` | Structural baselines (TopoGreedy, NoBudget), sensitivity to the risk budget, planning time on the real graphs and the statistics of the makespan bound. |
| `09_metaheuristic.py` | Genetic algorithm and ant colony optimization on the selection sub-problem: parameter tuning (`tune`), comparison with LPDP (`main`) and timing (`time`). |
| `11_submission_supplement.py` | Random selection with 100 seeds and the corresponding tests (`seeds`); calibration errors (`calib`); sensitivity to the horizon and expected against realized hit rates (`D expreal`). |
| `14_budget_vs_random.py` | Repeats the 100-seed random-selection experiment under a smaller risk budget (argument: the budget). |
| `13_selection_gain.py` | Instance-level analysis of the selection gain: room to select, expected gain estimated at planning time and realized gain (argument: the budget). |
| `12_case_study.py` | The example plan of Supplementary Table S4 before and after recovery. |
| `15_rl_baseline.py` | REINFORCE agent on the selection sub-problem, with the same budget as the metaheuristics (`main`, optional number of processes; `summary`). |
| `16_calibration_methods.py` | Comparison of rank-bucket, Platt and isotonic calibration: calibration errors and the plans obtained with each calibrator. |
| `17_variant_pipeline.py` | Robustness experiments: the low-resource split (`lr50`) and other completion models (`transe`, `complex`, `distmult_lr01`); each variant runs steps 1–3, 9–10 and 13 with the redirected paths. |
| `17_variant_pipeline.py` (continued) | `top10` and `top20` run the main experiment with larger candidate pools (`results/tables/top10/`, `top20/`); `strict` runs it on the leakage-controlled split (`data/processed_strict/`, `results/tables/strict/`). `--skip-train` reuses existing data and predictions. |
| `20_published_baselines.py` | Planning methods from the literature on the plan graphs of the main experiment: exact minimum makespan by integer programming, critical-path list scheduling, ant colony optimization over prerequisite-respecting sequences and the longest single path (`results/tables/published/`; Table 4 and Supplementary Table S13). |
| `22_text_details.py` | Prints the per-instance statistics quoted in the text that the summary tables do not hold (refilling in recovery; realized hit rate of the selected completed edges by candidate rank). |
| `21_rerun_all.sh` | Runs the whole pipeline: `A` all experiments that do not measure time, `B` the timing experiments (on an otherwise idle machine), `variants` the robustness experiments. |
| `18_lr_selection.py` | Collects the validation mean reciprocal rank of every trained model from the training logs (`results/tables/lr_selection/logs/`) and writes `lr_selection.csv`. |
| `08_figures.py` | Plots the result tables. `--sr DIR` writes the data figures of the article (Figs. 2–4) as vector PDF and 600 dpi PNG; `--zh` writes the figures of the Chinese version. |

### Requirements

Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3 (`scipy.optimize.milp` with HiGHS for the exact solution), PyTorch 2.13.0 (CPU build is sufficient) and Matplotlib 3.10.9.

```
pip install numpy==2.2.6 scipy==1.15.3 torch==2.13.0 matplotlib==3.10.9
```

The results in the article were obtained on an AMD EPYC 9654 processor with 503 GB of memory and no GPU, as sequential single processes (except where a process count is given). Steps 1–17 take about 35 minutes on this machine; the REINFORCE baseline takes about 2 minutes, the comparison of calibration methods about 1 minute and each robustness variant 2–10 minutes including training. The times of all steps grow considerably when other experiments run at the same time.

### Original data (needed for step 1 only)

Step 1 reads the original data files, which are distributed by their publishers and are not part of this archive. Place them under `data/raw/` as follows.

| Path under `data/raw/` | Source |
|---|---|
| `al-cpl/data/{data_mining,geometry,physics,precalculus}.preqs` | AL-CPL concept prerequisite data (Liang et al., 2018; see References), https://github.com/harrylclc/AL-CPL-dataset |
| `uiuc-cpl/cs_courses.csv`, `uiuc-cpl/cs_edges.csv`, `uiuc-cpl/cs_preqs.csv` | UIUC-CPL course dependency and concept prerequisite data (Liang et al., 2017; see References), https://github.com/harrylclc/eaai17-cpr-recover |
| `onet/db_30_0_text/{Skills,Knowledge,Abilities,Content Model Reference,Related Occupations,Job Zones}.txt` | O*NET 30.0 database, text version, https://www.onetcenter.org/db_releases.html |
| `esco/{occupations_en,occupationSkillRelations_en,broaderRelationsSkillPillar_en}.csv` | ESCO occupation and skill classification, English CSV export, https://esco.ec.europa.eu |

Steps 2–26 need only `data/` and `results/tables/`.

### Reproduction steps

Run the commands from the root of the archive. The times are those of a rerun on the hardware described above.

| Step | Command | Output (`results/tables/` unless stated) | Time |
|---|---|---|---|
| 1 | `python3 code/04_build_all.py` | `data/processed/graphs/*.tsv`, `data/processed/splits/*`, `data/processed/graphs_meta.json` | 4 s |
| 2 | `python3 code/05_kgc.py` | `data/processed/preds/<graph>.json` | 67 s |
| 3 | `python3 code/07_experiments.py` | `main_comparison.csv`, `recovery.csv`, `incremental.csv`, `ilp_comparison.csv`, `scaling.csv` | 60 s |
| 4 | `python3 code/08_experiments_supplement.py` | `baselines.csv`, `B_sensitivity.csv`, `realgraph_cost.csv` | 39 s |
| 5 | `python3 code/08_experiments_supplement.py makespan_bound` | `makespan_bound.csv` | 26 s |
| 6 | `python3 code/09_metaheuristic.py tune 40` | `metaheuristic_tuning.csv` | 20 s |
| 7 | `python3 code/09_metaheuristic.py main 40` | `metaheuristic_detail.csv`, `metaheuristic_summary.csv` | 48 s |
| 8 | `python3 code/09_metaheuristic.py time 8` | `metaheuristic_timing.csv` | 23 s |
| 9 | `python3 code/11_submission_supplement.py seeds calib` | `random_seeds_long.csv`, `random_seeds_summary.csv`, `calibration.csv` | 368 s |
| 10 | `python3 code/11_submission_supplement.py D expreal` | `D_sensitivity.csv`, `expected_vs_realized.csv` | 26 s |
| 11 | `python3 code/14_budget_vs_random.py 2` | `budget_B2/random_seeds_*.csv` | 280 s |
| 12 | `python3 code/14_budget_vs_random.py 1` | `budget_B1/random_seeds_*.csv` | 195 s |
| 13 | `python3 code/13_selection_gain.py 4` | `selection_gain.csv`, `selection_gain_summary.csv` | 344 s |
| 14 | `python3 code/13_selection_gain.py 2` | `budget_B2/selection_gain*.csv` | 268 s |
| 15 | `python3 code/13_selection_gain.py 1` | `budget_B1/selection_gain*.csv` | 174 s |
| 16 | `python3 code/12_case_study.py` | `case_study.csv` | 1 s |
| 17 | `python3 code/15_rl_baseline.py main 40` | `rl_detail.csv`, `rl_summary.csv` | 2 min |
| 18 | `python3 code/16_calibration_methods.py` | `calibration_methods.csv`, `calibration_methods_instances.csv`, `calibration_methods_summary.csv` | 1 min |
| 19 | `python3 code/17_variant_pipeline.py lr50` | `lr50/` (main comparison, calibration, random seeds, selection gain, recovery) and `data/processed_lr50/` | 10 min |
| 20 | `python3 code/17_variant_pipeline.py transe`, then `complex` and `distmult_lr01` | `transe/`, `complex/`, `distmult_lr01/` (same tables) and `data/processed/preds_<model>/` | 3–6 min each |
| 21 | `python3 code/18_lr_selection.py` and `python3 code/08_figures.py --sr figures` | `lr_selection.csv`; Figs. 2–4 in `figures/` | 5 s |
| 22 | `python3 code/05_kgc.py --topk 20 --preds data/processed/preds_top20`, then `python3 code/17_variant_pipeline.py top10 --skip-train` and `python3 code/17_variant_pipeline.py top20 --skip-train` (the pool of 10 is the first ten candidates of the same file) | `data/processed/preds_top20/`, `top10/` and `top20/` (main comparison, calibration, random seeds, selection gain, recovery) | 19 min and 15–25 min |
| 23 | `LPDP_PREDS=../data/processed/preds_top20 LPDP_TABLES=../results/tables/top20 python3 code/16_calibration_methods.py` | `top20/calibration_methods*.csv` (the three calibrators on the pool of 20) | 2 min |
| 24 | `python3 code/17_variant_pipeline.py strict` | `data/processed_strict/`, `strict/` (same tables as step 19) | 4 min |
| 25 | `python3 code/20_published_baselines.py 3` | `published/scheduling*.csv`, `published/paths*.csv`, `published/aco.csv` | 2 min |
| 26 | `python3 code/22_text_details.py` | printed statistics quoted in the text (recovery detail; hit rate by rank) | 1 min |

The last argument of steps 6–8 and 17 is the number of worker processes; it only changes the running time. Step 21 reads the training logs in `results/tables/lr_selection/logs/`, which are the logs of step 2 and of the trainings of step 20.

### Parameters

| Parameter | Value |
|---|---|
| Horizon D | 2 (1, 2 and 3 in the sensitivity analysis) |
| Risk budget B | 4 (0, 2, 4 and 8 in the sensitivity analysis; the selection-gain analysis also uses B = 2 and B = 1) |
| Semester capacity K | 3 (K = 5 is also reported) |
| Semester budget T | M* + 2, where M* is the sum of the widths of the topological layers |
| Planning goals | 30 goals sampled at random from the head entities of the test queries of each graph (seed 0) |
| Completion model (DistMult, main experiments) | embedding dimension 64, Adagrad, learning rate 0.01, batch size 4096, 8 negative samples per positive example, at most 120 epochs, seed 42; the mean reciprocal rank on the validation queries (at most 400) is computed every 5 epochs and training stops when it has not improved for 10 consecutive evaluations |
| Other completion models | TransE and ComplEx with the same protocol; DistMult additionally with learning rate 0.1. The learning rate of each model was chosen from 0.01 and 0.1 by the mean validation mean reciprocal rank over the nine graphs (`lr_selection.csv`): 0.01 for TransE, 0.1 for ComplEx and DistMult. The main experiments keep the pre-specified rate 0.01 of DistMult. |
| Low-resource split | training/validation/test = 5:2.5:2.5 (seed 42), DistMult with learning rate 0.01 retrained |
| Candidate pool | top-5 candidates of each query; top-10 and top-20 in the larger-pool experiment (Supplementary Table S11) |
| Data split | random 8:1:1 (seed 42); leakage-controlled split with the validation and test triples implied by the training graph moved to the training set (`04_build_all.py --strict`, Supplementary Table S12) |
| Confidence calibration | rank buckets: empirical hit rate of each rank among the validation candidates of the planning relations (the prerequisite and requirement relations used for planning), with Laplace smoothing; compared with Platt scaling and isotonic regression on the logit, fitted on the same candidates |
| Random selection | 100 seeds (0–99); each seed plans every goal once |
| Genetic algorithm | population 50, 200 generations, mutation rate 0.2, tournament size 2; 5 seeds (0–4) |
| Ant colony optimization | 50 ants, 200 iterations, α = 1, β = 2, ρ = 0.1; 5 seeds (0–4) |
| REINFORCE baseline | 10,000 episodes per instance (the budget of the metaheuristics), 5 seeds (0–4), two-layer perceptron with 16 hidden units, learning rate 0.05, running-average baseline; additionally 50,000 episodes with one seed |
| Tuning of the metaheuristics | parameter grid on 8 goals of each of 4 graphs: mutation rate 0.1, 0.2, 0.4 and tournament size 2, 3 for the genetic algorithm; β = 1, 2, 5 and ρ = 0.1, 0.3 for ant colony optimization |
| Scaling experiment | random layered directed acyclic graphs with 8 layers and 100, 200, 500, 1,000 or 2,000 nodes, about 2.5n edges, into which 3–20 new prerequisite edges are injected |
| Incremental replanning | 6 chain-type graphs, 12 goals per graph; 15% of the observed prerequisite edges within the plan (at most 25) are set to arrive late |
| Failure recovery | 9 graphs, 20 goals sampled per graph; K = 3 and K = 5 |

## 4. Result tables (`results/tables/`) and the items of the article

| Item of the article | File and columns |
|---|---|
| Table 1 | `graphs_meta.json` (entities, relations, triples); `data/processed/preds/<graph>.json`, key `hit_rate` (top-1 hit rate); `realgraph_cost.csv`, column `avg_plan_ms` (planning time) |
| Table 2 | `main_comparison.csv` (K = 3; rows `LPDP` and `LPDP-uncalibrated`: within-budget rate, R, hit rate, semesters); `random_seeds_summary.csv` (mean, s.d. and two-sided Monte Carlo P of random selection) |
| Table 3 | `metaheuristic_summary.csv` (objective, hit rate, semesters); `metaheuristic_timing.csv` (time per run) |
| Table 4 | `published/scheduling_summary.csv` (B = 4: mean makespan of LPDP, critical-path list scheduling and the exact minimum; B = 0 in Supplementary Table S13), `published/paths_summary.csv` (single path: coverage and length; mean makespan of the ant colony sequences) |
| Fig. 1 | Schematic of the method; no data |
| Fig. 2 | `calibration.csv`, columns `p_calib_k` (calibrated confidence of rank k) and `test_hit_k` (hit rate of rank k on the test set), k = 1–5, for `onet_job`, `edu_course_tc` and `esco_job` |
| Fig. 3 | `scaling.csv`, columns `plan_size`, `time_inc_ms`, `time_full_ms` |
| Fig. 4 | `selection_gain_summary.csv` (B = 4), `budget_B2/selection_gain_summary.csv` and `budget_B1/selection_gain_summary.csv`, rows `all`, `no_room` and `effective` |
| Supplementary Table S1 | Qualitative comparison; no data file |
| Supplementary Table S2 | `calibration.csv`, columns `top1_valid`, `top1_test`, `ece_raw`, `ece_calib`, `brier_raw`, `brier_calib` |
| Supplementary Table S3 | `recovery.csv` (K = 3) |
| Supplementary Table S4 | `case_study.csv` |
| Supplementary Table S5 | `incremental.csv` |
| Supplementary Table S6 | `B_sensitivity.csv` |
| Supplementary Table S7 | `baselines.csv` |
| Supplementary Table S8 | `calibration_methods.csv` (ECE, Brier score, hit rate of the plans and P against random selection for every calibrator); `calibration_methods_summary.csv` (instance-level comparison with rank-bucket calibration) |
| Supplementary Table S9 | `lr50/calibration.csv` (top-1 hit rates), `lr50/main_comparison.csv`, `lr50/random_seeds_summary.csv`, `lr50/selection_gain_summary.csv` |
| Supplementary Table S10 | the same files in `transe/`, `complex/` and `distmult_lr01/` |
| Supplementary Table S11 | `top10/` and `top20/` (the files listed for Table 2 and Supplementary Table S9); last block: `top20/calibration_methods.csv`, rows `isotonic` |
| Supplementary Table S12 | `strict/` (the same files); `data/processed_strict/graphs_meta.json`, key `implied_moved` (triples moved to the training set) |
| Supplementary Table S13 | `published/scheduling_summary.csv` and `published/scheduling.csv` (B = 4 and B = 0: makespans, lower bound, M*, solving time); `published/aco.csv` (makespan of every ant colony run) |
| Results, REINFORCE baseline | `rl_summary.csv` (objective, R, hit rate, time; columns `eq`, `better`, `worse`), `rl_detail.csv` (every run) |
| Results, comparison with the exact solution | `ilp_comparison.csv` |
| Results, makespan against the layered packing length M* | `makespan_bound.csv` |
| Results, expected against realized plan-level hit rate | `expected_vs_realized.csv`; `calibration_methods.csv`, columns `expected` and `hit` |
| Results, sensitivity to the horizon | `D_sensitivity.csv` |
| Results, tuning and convergence of the metaheuristics | `metaheuristic_tuning.csv`; `metaheuristic_detail.csv` (column `budget`: number of solution constructions) |
| Results, per-instance selection gain | `selection_gain.csv`; `random_seeds_long.csv` (result of every seed on every goal) |
| Results, recovery detail and hit rate by rank | printed by `22_text_details.py` |
| Methods, choice of the learning rate | `lr_selection.csv` and the training logs in `lr_selection/logs/` |

Values in the article are rounded from the full-precision values in these files. All text labels in the scripts and in the tables are in English.

## References

Liang, C., Ye, J., Wu, Z., Pursel, B. & Giles, C. L. Recovering concept prerequisite relations from university course dependencies. In *Proc. 31st AAAI Conf. Artif. Intell.* 4786–4791 (2017).

Liang, C., Ye, J., Wang, S., Pursel, B. & Giles, C. L. Investigating active learning for concept prerequisite learning. In *Proc. 32nd AAAI Conf. Artif. Intell.* 7913–7919 (2018).
