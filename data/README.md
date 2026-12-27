# Data Setup

Raw competition CSV files are not redistributed in this repository.

Download the official **DSC LOGIKA UI 2026** dataset from Kaggle and place all files under `data/`:

```text
data/
├── train_applications.csv          # 70,000 labeled loan applications (target: 90+ DPD in 12m)
├── test_applications.csv           # 30,000 unlabeled test applications
├── customer_profiles.csv           # 100,000 customer demographic/income profiles
├── previous_applications.csv       # 201,984 historical loan applications
├── repayment_history.csv           # 1,361,341 installment repayment records
├── account_behavior.csv            # 1,084,418 monthly account summaries
├── bureau_observations.csv         # 797,563 credit bureau snapshots
├── ecommerce_transactions.csv      # 4,359,817 e-commerce purchase items
└── sample_submission.csv           # 30,000 test application_ids
```

## Download via Kaggle CLI

```bash
kaggle competitions download -c data-science-competition-logika-ui-2026 -p data
unzip data/data-science-competition-logika-ui-2026.zip -d data
```

## Schema & Rules

- **Target (`train_applications.csv` only):** `1` if the loan reaches `90+ DPD` within 12 calendar months after origination, `0` otherwise (`13.58%` positive rate).
- **Information cutoff:** every feature must use only events strictly available at or before each application's `decision_datetime` (see [`../docs/data_guide.md`](../docs/data_guide.md)).
- **Submission format:** CSV with columns `application_id,default_probability` (30,000 rows, finite values in `[0, 1]`).
