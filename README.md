# DSC LOGIKA UI 2026 — Consumer Credit Risk

Solution by team **IndomaretLabtekV** (`DSC0052`) for the [Data Science Competition (DSC) LOGIKA UI 2026](https://www.kaggle.com/competitions/data-science-competition-logika-ui-2026), organized by Universitas Indonesia.

The task is to predict the probability that a consumer loan reaches **90+ Days Past Due (DPD)** within 12 calendar months of origination using only point-in-time information available at `decision_datetime`. Submissions are evaluated by the two-sample **Kolmogorov–Smirnov (KS)** statistic.

| Evaluation | Metric | Score |
| --- | --- | ---: |
| Out-of-Fold (70,000 rows, pooled) | KS ↑ | **0.52558** |
| Out-of-Fold (15 folds, mean ± SD) | KS ↑ | **0.52800** ± 0.00827 |
| Out-of-Fold (70,000 rows, pooled) | ROC AUC ↑ | **0.84611** |
| Public Leaderboard (~30% test) | KS ↑ | **0.56822** |
| Private Leaderboard (~70% test) | KS ↑ | **0.54320** |

Hardware: Kaggle Notebook with 2× NVIDIA Tesla T4 GPUs (XGBoost and CatBoost on GPU; LightGBM and inference on CPU). Full end-to-end execution from raw CSVs to final submission completes in **~28.5 minutes**.

---

## Architecture

![DSC LOGIKA UI 2026 Architecture](assets/architecture.svg)

---

## Problem & Data

A relational Indonesian consumer-lending dataset spanning **70,000 training applications** (`13.58%` default rate), **30,000 test applications**, and six linked behavioral tables (~7.9M historical rows total):

| Table | Rows | Contents |
| --- | ---: | --- |
| `train_applications` / `test_applications` | 70,000 / 30,000 | Loan terms, `decision_datetime`, binary `target` (train only) |
| `customer_profiles` | 100,000 | Demographics, employment, income, dependents, housing |
| `previous_applications` | 201,984 | Prior loan applications and approval/rejection history |
| `repayment_history` | 1,361,341 | Historical installments, due dates, payments, and DPD |
| `account_behavior` | 1,084,418 | Monthly balances, cash inflows/outflows, account activity |
| `bureau_observations` | 797,563 | Credit bureau scores, utilization, inquiries, delinquencies |
| `ecommerce_transactions` | 4,359,817 | Online purchase items, categories, unit prices, payment methods |

- **Thin-file challenge.** Exactly `30%` of applications (30,000 customers) have no prior loan history (`has_history = 0`), meaning they lack repayment, account, and previous-application blocks and must rely on application, bureau, and e-commerce signals.
- **Strict point-in-time cutoff.** Only information available before `decision_datetime` is allowed. See [`docs/context.md`](docs/context.md) and [`docs/data_guide.md`](docs/data_guide.md).

## Key Findings

- **Delinquency behaves like a Markov chain.** The hazard of missing a payment jumps from `0.14` after an on-time installment to `0.71` after a single late payment. Modeling each customer's 5-state DPD transition matrix with empirical Bayes shrinkage (`α = 5`) toward a label-free population matrix (`mk_*`, 10 features) was the **only late-stage addition that improved both OOF (`+0.00132`) and Public LB (`+0.00485`)**.
- **E-commerce price level (`pp_*`) is the highest-density signal.** Standardizing log unit prices per product category against strictly prior months measures whether a customer buys above or below category norms. It transfers cleanly to thin-file customers, contributes **`27.4%` of total LightGBM gain** (`1.61%` per column vs `0.41%` average), and lifted Public LB by `+0.016`.
- **Feature quality dominates model complexity.** A rank-Gauss Logistic Regression on the engineered matrix already reached `0.55835` Public KS (vs `0.500–0.507` for raw GBDT baselines), showing that most of the lift came from behavioral and cross-channel features rather than complex architectures.
- **Simple locked global models beat complex OOF-winners.** Segment-specific trees (`eight_seg`, `xgb_seg16`), smooth/neural ensembles (`MLP`, `RealMLP`, `FM`, varying-coefficient `N7`), and tabular foundation models (`Kumo`, `Causilo`, `TabPFN`) pushed OOF higher (`up to 0.53047`) but consistently dropped Public KS (`0.5588–0.5653`). Across six late Markov-era submissions, OOF and Public correlated at `−0.89`.
- **Clean split & zero leakage.** Audit confirmed zero duplicate IDs, zero customer overlap between train and test, zero post-cutoff events, and an adversarial train-vs-test AUC of `0.501`, validating 5-fold `StratifiedKFold`.

## Final Approach (`v72`)

1. **Leakage-free feature pipeline (242 features, built with Polars).**
   - Strict per-table temporal cutoffs (`due_date`, `available_datetime`, `transaction_datetime <= decision_datetime`; completed calendar months only for `account_behavior`).
   - Order-level deduplication before e-commerce aggregation, deterministic tie-breaking, and zero target encoding.
   - Eight feature families: Credit Bureau (`50`), E-Commerce (`40`), Account Cash-Flow (`38`), Repayment (`36`), Application & Cross-Table Ratios (`26`), Previous Applications (`25`), Category Price-Level Z-Scores (`17`), and Repayment Markov Chain (`10`).
2. **Six global GBDTs (90 boosters total).**
   - Three families — **LightGBM**, **XGBoost**, and **CatBoost** — each in two capacities (standard and shallow `_s`), locked before the Markov block was added.
   - Trained across **5-fold StratifiedKFold × 3 split seeds (`42, 7, 2026`)** = 15 boosters per model, with inner `1/7` early stopping and `1.15×` full-fold refit.
3. **Zero-tuning equal-rank blend.**
   - Probabilities are averaged across seeds/folds per model, converted to normalized ranks (`rank / 30,000`), and averaged with equal weights across all six models.
   - No tuned blend weights, no second-stage stacking, and no postprocessing (monthly logit offsets dropped Public KS by `−0.00207`).

### Selected Iterations

| Version | Model Family | Idea | OOF KS | Public KS | Decision |
| --- | --- | --- | ---: | ---: | --- |
| Baseline | GBDT | Initial LightGBM / XGBoost / CatBoost | — | 0.5005–0.5066 | Baseline |
| `v39c` | Linear | Rank-Gauss Logistic Regression on engineered features | — | 0.55835 | Sanity check |
| `v39a` | Global GBDT | 6 global GBDTs (232 features, pre-Markov) | 0.52448 | 0.56337 | Locked base |
| `v31` / `v70` | Foundation | GBDT + Causilo + Kumo / Kumo + spline + offset | 0.52613 | 0.56405–0.56470 | Rejected |
| **`v72`** | **GBDT + Markov** | **6 global GBDTs + 10 Markov features (3 seeds, 90 boosters)** | **0.52558** | **0.56822** | **Final (Private 0.54320)** |
| `v74` | Segment | Segment trees split by `has_history` (`eight_seg`) | 0.52706 | 0.56533 | Rejected |
| `v75` | Smooth | Segment trees + MLP (`recipe C`) | 0.52861 | 0.56374 | Rejected |
| `v76` | Smooth | Segment trees + VC + FM + MLP + RealMLP (`N7`) | 0.53047 | 0.55882 | Rejected |

Full experiment registry, negative results, and leakage audit details are in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── assets/
│   └── architecture.svg                               # v72 end-to-end pipeline diagram
├── data/
│   └── README.md                                      # Dataset download & table schema guide
├── docs/
│   ├── EXPERIMENTS.md                                 # Experiment registry, negative results & audit
│   ├── context.md                                     # Official competition brief & KS evaluation code
│   └── data_guide.md                                  # Cutoff rules & feature engineering guidelines
└── notebooks/
    └── DSC0052_IndomaretLabtekV_Notebook.ipynb        # Final reproducible v72 submission notebook
```

Raw competition CSVs, trained booster dumps, OOF/submission artifacts, intermediate notebooks, and exploratory scripts are excluded from this curated portfolio repository.

## Reproducing

### 1. Environment & Data

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the eight competition CSVs and `sample_submission.csv` into `data/` following [`data/README.md`](data/README.md):

```bash
kaggle competitions download -c data-science-competition-logika-ui-2026 -p data
unzip data/data-science-competition-logika-ui-2026.zip -d data
```

### 2. Running the Final Notebook

Open [`notebooks/DSC0052_IndomaretLabtekV_Notebook.ipynb`](notebooks/DSC0052_IndomaretLabtekV_Notebook.ipynb) on Kaggle (**GPU T4 ×2** recommended) with the `data-science-competition-logika-ui-2026` dataset attached and run all cells with `Settings.RUN_MODE = 'end_to_end'`.

The notebook builds all 242 features from raw CSVs, runs the full leakage audit, trains all 90 boosters, prints pooled/per-fold/per-quarter/thin-file validation metrics, and writes `submission.csv` (30,000 rows) in ~28.5 minutes.

## Team

**IndomaretLabtekV** (Institut Teknologi Bandung):
- [Riantama Putra](https://github.com/veinsan)
- [Athilla Zaidan Zidna Fann](https://github.com/AthillaZaidan)
- [Nicholas Wise Saragih Sumbayak](https://github.com/nicholaswisee)
