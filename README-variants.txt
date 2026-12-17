LPDP Supplementary Data, variant data.

This archive holds the derived data of two robustness experiments of the article; the code, the result tables
and the data of the main experiments are in LPDP-SupplementaryData.zip (see its README.md).

data/processed_lr50/    low-resource split (training/validation/test = 5:2.5:2.5; see README step 19): graphs/,
                        splits/, preds/ (DistMult, learning rate 0.01) and graphs_meta.json
data/processed_strict/  leakage-controlled split (step 24): graphs/, splits/, preds/ and graphs_meta.json;
                        graphs_meta.json records under 'implied_moved' how many validation and test triples
                        implied by the training graph were moved to the training set
