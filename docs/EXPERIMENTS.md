# Experiment Log

This document summarizes the feature engineering findings, model family comparisons, negative results, and validation checks behind our final **DSC LOGIKA UI 2026** (`v72`) submission.

## 1. Feature Families & Gain Attribution

The final pipeline constructs **242 point-in-time features** per application from seven relational tables using Polars, with zero target encoding and strict `decision_datetime` cutoffs:

| Family | Prefixes | Columns | Share of LGB Gain | Gain / Column | Core Signals |
| --- | --- | ---: | ---: | ---: | --- |
| Category price level | `pp_*` | 17 | **27.4%** | **1.61%** | Log unit price z-score vs strictly prior months per category |
| Repayment history | `rp_*`, `rq_*`, `sv_*` | 36 | 20.1% | 0.56% | Max DPD per window, late streaks, first-installment behavior |
| Credit bureau | `bc_*`, `bh_*`, `bp_*`, `bz_*` | 50 | 18.5% | 0.37% | Per-provider scores, score trends, external inquiries, utilization |
| E-commerce behavior | `ec_*`, `ec2_*` | 40 | — | — | 30-day order acceleration, cancellations, late-night purchasing |
| Account cash flow | `ac_*`, `cf_*` | 38 | — | — | Free cash flow, non-salary inflow share, balance trend |
| Application & ratios | *(none)* | 26 | — | — | `dti_total`, `income_verif_ratio`, `has_history` |
| Previous applications | `pv_*`, `ob_*` | 25 | — | — | Prior rejection rate, remaining scheduled obligations |
| Repayment Markov chain | `mk_*` | 10 | 6.5% | **0.65%** | 3/6/12-step absorbing 90+ probabilities, `mk_entry`, `mk_cure`, `mk_escalate` |

Top three individual features by mean gain across all 15 LightGBM boosters: `pp_mean`, `rp_frac_dpd1`, and `pp_trim`. The Markov block complements rather than replaces static repayment rates (`rp_frac_dpd1` remained the #2 feature overall).

## 2. Model Families Evaluated

| Family | Goal | Candidates | Best Public KS | Decision |
| --- | --- | --- | ---: | --- |
| A — Global structured | Core tabular signal | LightGBM, XGBoost, CatBoost (std + shallow) | 0.56337 | Keep (locked base) |
| B — Repayment dynamics | Sequential delinquency hazard | 5-state Markov chain (`mk_*`) on top of Family A | **0.56822** | **Keep (final `v72`)** |
| C — Segment models | Specialize for 30% thin-file (`has_history=0`) | Per-segment trees (`eight_seg`, `xgb_seg16`) | 0.56533 | Reject |
| D — Smooth / neural | Different inductive bias | MLP, RealMLP, FM, varying-coefficient (`N7`) | 0.56374 | Reject |
| E — Foundation models | Pretrained relational/tabular models | Kumo, Causilo, TabPFN | 0.56470 | Reject |

## 3. Experiment Registry

| ID | Family | Description | OOF KS | Public KS | Status |
| --- | --- | --- | ---: | ---: | --- |
| Base | GBDT | Initial LightGBM / XGBoost / CatBoost | — | 0.5005–0.5066 | Baseline |
| `v39c` | Linear | Rank-Gauss Logistic Regression on engineered features | — | 0.55835 | Sanity check |
| `v39a` | Global GBDT | 6 clean global GBDTs (232 features) | 0.52448 | 0.56337 | Locked base |
| `v31` | Foundation | GBDT + Causilo + Kumo | 0.52613 | 0.56405 | Rejected |
| `v70` | Foundation | Kumo + spline + monthly logit offset (`goal054`) | *(diff split)* | 0.56470 | Rejected |
| `v71` | Dynamics | 6 global GBDTs + Markov block (2 seeds) | — | 0.56649 | Superseded by `v72` |
| `v71c` | Postprocessing | `v71` + per-month decision logit offset | — | 0.56442 | Rejected (`−0.00207`) |
| **`v72`** | **Dynamics** | **6 global GBDTs + Markov block (3 seeds, 90 boosters)** | **0.52558** | **0.56822** | **Final (Private `0.54320`)** |
| `v73` | Dynamics | `v72` scaled to 8 seeds | 0.52577 | 0.56719 | Rejected |
| `v74` | Segment | `eight_seg` (8 trees + segment split) | 0.52706 | 0.56533 | Rejected |
| `v74b` | Segment | `xgb_seg16` (per-segment XGBoost, 16 seeds) | 0.52783 | 0.56225 | Rejected |
| `v75` | Smooth | Segment trees + MLP (`recipe C`) | 0.52861 | 0.56374 | Rejected |
| `v76` | Smooth | Segment trees + VC + FM + MLP + RealMLP (`N7`) | 0.53047 | 0.55882 | Rejected |

## 4. Negative Results Summary

| Experiment | Hypothesis | Observed Result | Why Rejected |
| --- | --- | --- | --- |
| Per-segment trees (`has_history`) | Better specialization for 30% thin-file group | OOF `+0.002`, Public `−0.003` to `−0.006` | Did not transfer to LB |
| Smooth/neural ensemble (`N7`) | Orthogonal inductive bias | OOF `+0.0047`, Public `−0.0094` (~3.4 SD drop) | Overfit OOF; failed LB |
| Tabular foundation models | Richer relational representations | Public `0.5533`–`0.5647` | Below locked 6-GBDT + Markov |
| Second-stage stacking | Residual correction | Same gain on randomized control blocks | Stacking artifact |
| Suspicious-label down-weighting | Cleaner training labels | `−0.002` to `−0.0035` | Discarded real signal |
| Pseudo-labeling | Extra unlabeled volume | ~`0.000` gain on 70k labeled rows | Unnecessary complexity |
| Hyperparameter retuning (LGB/XGB) | Better tree settings | None beat locked `v22` recipe | Already saturated |
| Monthly decision-date logit offset | Temporal drift correction | Public `−0.00207` | Pure noise |
| 150 literature feature ideas & 300 cross-table cols | Residual predictive signal | Failed randomized control / 4-of-5 fold gate | Null effect |
| State-space / decay filters | Smoother behavioral estimates | Matched randomized control | Failed control gate |

## 5. Validation Breakdown & Public–Private Behavior

### Final `v72` Validation Breakdown (70,000 OOF Rows)
- **Pooled OOF KS:** `0.52558` (ROC AUC `0.84611`)
- **Per-fold KS (15 folds):** `0.52800 ± 0.00827` (range `0.51642` – `0.54648`)
- **By decision quarter:** Q1 `0.514` (weakest) through Q2 `0.542` (strongest)
- **By loan history:** `0.497` without prior loan history (`30%`) vs `0.537` with prior loan history (`70%`)

### Why Public (`0.56822`) Exceeded OOF (`0.52558`) & Final Private (`0.54320`)
- All leakage checks passed: zero validation-fold preprocessing, zero validation-fold early stopping, zero target encoding, zero duplicate/shared customer IDs, zero tuned thresholds or ensemble weights, and zero test labels used.
- Because the public split contains ~9,000 rows (KS sampling SD `≈ 0.011`, plus `≈ +0.003` small-sample max-statistic upward bias), our pre-close audit explicitly flagged that **Private KS would likely settle closer to OOF** than Public.
- Final Private KS (`0.54320`) landed right between OOF (`0.52558`) and Public (`0.56822`), validating the choice of the locked, low-complexity `v72` recipe over higher-OOF but over-parameterized candidates (`v75`, `v76`).

## 6. Files Excluded from This Repository

This is a curated portfolio version of the competition workspace. Raw CSVs, saved booster files (`results-final/`, 54 MB), exploratory scripts (`eda/`, `scripts/`), intermediate notebooks, internal integration patches, agent handoff logs, and external reference notebooks are intentionally excluded.
