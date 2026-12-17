# NG-TRF: signature-free web attack detection on duplicate-free HTTP benchmarks

Code and data splits for the paper *"A Compact Transformer with Hashed Character N-Gram Embeddings for Signature-Free Web Attack Detection: Evaluation on Duplicate-Free HTTP Benchmarks"* (ICAIIT 2026).

## Data (not redistributed)
- CSIC 2010 HTTP dataset: https://www.tic.itefi.csic.es/dataset/ (files `normalTrafficTraining.txt`, `normalTrafficTest.txt`, `anomalousTrafficTest.txt`).
- HttpParamsDataset: https://github.com/Morzeux/HttpParamsDataset (`payload_full.csv`, master branch, accessed December 2026).

Edit the paths at the top of the scripts (`/tmp/data/...`) to your local copies.

## Steps
1. `python src/prepare_csic.py` – parse CSIC 2010 into a dataframe (method, path, query, body; headers removed).
2. `python src/leakage_check.py` – normalisation, removal of conflicting labels, deduplication after normalisation, cross-split overlap and digit-template near-duplicate check.
3. `python src/run_experiment.py --data csic|params --model M --seed S` for M in `sig libinj lr svm rf cnn lstm trf ngtrf` (+ `trf_raw ngtrf_raw` on params) and S in 0,1,2. Neural models: max 20 epochs, early stopping (patience 4) on validation F1, best checkpoint restored.
4. `python src/run_holdout.py --data params --model M --seed S --holdout xss|path-traversal|cmdi` – held-out attack family test (seeds 0–2), summarised by `src/aggregate_holdout.py`.
4b. `python src/obfuscation_values.py S M` – CSIC 2010 obfuscation test with the transforms applied to decoded parameter values only (the values reported in the paper; the request-line variant is kept as `obf_*_requestline` in the per-seed files).
5. `python src/aggregate.py` – means/std, recall at the SVM's FPR, exact McNemar tests with Holm correction → `results/summary.json`.
6. `python src/latency.py` – per-request CPU inference time (1 thread, test split processed in batches).
7. `python src/bootstrap_ci.py` – 95% paired bootstrap intervals of the F1 difference to NG-TRF.

`splits/` holds the train/validation/test indices for every dataset and seed (indices refer to the deduplicated order produced in step 2). `results/per_seed/` holds per-seed metrics, confusion matrices, validation curves and obfuscation results.

Software: Python 3.13, PyTorch 2.15.0, scikit-learn 1.9.1, libinjection-python 1.1.6, CPU only (Intel Xeon 2.3 GHz).

## Round-2 additions (v1.1)
- `src/run_ablation.py --model trf|ngtrf --tag T [--lr X] [--buckets B] [--tokonly 1]` – learning-rate, embedding-capacity and whole-token controls (CSIC 2010, seeds 0–2) → `results/ablation/`.
- `src/run_holdout_wholetoken.py` – leave-one-family-out test for the whole-token variant; `src/holdout_ci.py` – recall with 95% bootstrap intervals → `results/holdout_ci.json`.
- `src/template_disjoint.py` – metrics on the template-disjoint part of each test split → `results/template_disjoint.json`.
- `src/obfuscation_per_sample.py` and `src/verify_semantics.py` – per-sample obfuscation predictions and independent sqlparse verification → `results/obfuscation_per_sample/`, `results/semantic_verification.json`.
- `src/bootstrap_ci.py` – paired bootstrap of F1 differences resampling unique samples across overlapping test splits → `results/bootstrap_ci.json`.
- `src/distilbert_latency.py` – DistilBERT-base size and single-core latency → `results/distilbert.json`.
- `results/mcnemar_httpparams_per_seed.txt` – per-seed McNemar counts, exact and Holm-adjusted p-values for HttpParamsDataset (CSIC 2010 values are in `results/summary.json`).
HttpParamsDataset version: commit 926670a (master), file `payload_full.csv`. Extra dependencies: sqlparse 0.6.1, transformers 5.27.1.
