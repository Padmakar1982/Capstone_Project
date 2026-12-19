# Zomato-Style Order Intelligence Capstone

A reproducible food-delivery analytics and ML platform covering data quality, ETA prediction, cancellation risk, customer intelligence, support assistance, and monitored API serving. Developed for the 1–20 December 2026 capstone sprint.

## Project results

| Metric | Verified result |
|---|---:|
| Raw orders / cleaned orders | 12,400 / 11,960 |
| Exact duplicates removed | 400 |
| ETA held-out RMSE | 4.9810 minutes |
| Cancellation-risk PR-AUC | 0.3385 |
| Customer segments | 3 |
| Item-based recommendation RMSE | 1.0055 |
| Recommendation baseline RMSE | 1.1751 |
| API/offline parity | 5 orders, difference < 1e-9 |
| API monitoring | 200 requests, 0 errors |
| Latency P50 / P95 / P99 | 13.95 / 17.63 / 23.48 ms |
| Shifted distance PSI | 9.5366 (significant drift) |
| City selection ratio | 0.7304 (fairness review required) |

> **Deployment status:** Local API checks and release gates passed. Docker was unavailable in the execution environment. Resolve the scikit-learn model-version mismatch before production deployment; the fairness ratio below 0.80 requires review.

## Installation and reproduction

The Capstone Project is configured to run in a Python 3.13.9 environment. The following steps describe the environment setup, dependency installation, project execution, and verification process:
Environment setup → Dependency installation → Data generation → Parts A–D → Part E verification → FastAPI server → API tests.
Use Python with the dependencies in `requirements.txt`. Run from the repository root. The generator uses seed **2026**; modelling scripts use seed **42**.

### Windows PowerShell

```powershell
# Create and activate the environment & Install dependencies
python --version
python -m venv .venv313
.\.venv313\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip install --only-binary=:all: --upgrade imbalanced-learn
python -m pip install --upgrade --only-binary=:all: shap
python -m pip check
python -c "import numpy, pandas, scipy, sklearn, imblearn, shap, xgboost, torch, fastapi; print('Imports successful')"

$env:PYTHONPATH="."

# Generate dataset
python data/generate_data.py

# Part A: Data cleaning and auditing
python -m scripts.partA_clean_and_audit

# Part B: Machine learning
python -m scripts.partB_eta
python -m scripts.partB_cancel
python -m scripts.partB_neural

# Part C: Customer intelligence
python -m scripts.partC_customer_intelligence

# Part D: Build semantic index
python -m scripts.partD_build_index

# Part D: Run local support assistant
$env:PARTD_MODE="local"
python -m scripts.partD_support_assistant

# Execute MLOps and Part E verification
# Validate model release gates and Deliberately failing release-gate execution
python -m mlops.pipeline_gates
python -m mlops.pipeline_gates --inject-constant

# Run Part E verification
python -m scripts.partE_serving_and_responsible_ai
python -m tests.api_checks
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Run API tests (Open PowerShell Terminal 2)
.\.venv313\Scripts\Activate.ps1

$env:PYTHONPATH="."
$env:PARTD_MODE="local"

# Verify server health
Invoke-RestMethod http://localhost:8000/health
# Run API verification
python -m tests.api_checks

```

Some local language models must be downloaded before offline execution. For a lightweight Part D smoke test, set `PARTD_MODE="stub"`; it uses heuristic triage and TF-IDF retrieval rather than the full neural retrieval path.

### Reproduction outputs

| Stage | Command or script | Output / result |
|---|---|---|
| Data generation | `data/generate_data.py` | 12,400 raw rows, 400 duplicates, 19,694 interactions |
| Part A | `scripts/partA_clean_and_audit.py` | 11,960 clean rows; split and audit report |
| Part B ETA | `scripts/partB_eta.py` | Saved ETA pipeline and regression report |
| Part B cancellation | `scripts/partB_cancel.py` | Risk pipeline, threshold JSON and report |
| Part B neural | `scripts/partB_neural.py` | PyTorch challenger checkpoint and report |
| Part C | `scripts/partC_customer_intelligence.py` | K=3; item-based RMSE about 1.0055 |
| Part D index | `scripts/partD_build_index.py` | Rebuilt Chroma cosine collection |
| Part D evaluation | `scripts/partD_support_assistant.py` | Ticket and retrieval evaluation report |
| Part E gates | `python -m mlops.pipeline_gates` | `PASS: all release gates` in verified local run |
| Part E report | `scripts/partE_serving_and_responsible_ai.py` | ETA RMSE 4.9810; cancel PR-AUC 0.3385 |
| API tests | `python -m tests.api_checks` | 200 predictions, 0 errors, offline/API equality |

The deliberately failing release-gate demonstration is:

```powershell
python -m mlops.pipeline_gates --inject-constant
```

It must fail with a nonzero exit code because the `items` feature is deliberately made constant.

## API

Start Uvicorn using the last command above, then open [API documentation](http://localhost:8000/docs) or [health endpoint](http://localhost:8000/health).

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Welcome message |
| GET | `/health` | `{"status":"ok"}` |
| GET | `/info` | Model names, versions and features |
| POST | `/predict/eta` | ETA minutes and model version |
| POST | `/predict/cancel-risk` | Cancellation probability, flag and saved threshold |
| POST | `/support/ask` | Grounded answer, refusal, sources and guardrail decisions |

## Dataset overview

The generator creates six CSV files and two JSON files. Part A additionally produces split and imputed datasets; Part D adds out-of-scope questions.

| File | Description |
|---|---|
| `orders.csv` | 12400 Orders: delivery, payment and cancellation information. |
| `restaurants.csv` | 240 restaurants: cuisine, rating, average preparation time and price tier. |
| `customers.csv` | 1,800 customers: city, monthly orders, average basket, promotion and late-night shares. |
| `anomaly_truth.csv` | 120 injected anomaly order IDs. |
| `interactions.csv` | 19,694 user-restaurant ratings over 80 restaurants; user_id is separate from customer_id. |
| `tickets.csv` | 600 labelled support tickets in six categories. |
| `help_center.json` | 18 policy documents with doc_id and text. |
| `golden_set.json` | 16 evaluation questions with expected_doc_id. |
| `train.csv / test.csv` | 9,568 / 2,392 rows, with missing values retained and outlier flags. |
| `train_imputed.csv / test_imputed.csv` | Training-derived imputation applied to both splits. |
| `oos_questions.json` | Eight out-of-scope policy questions. |

### `orders.csv` data dictionary

| Column | Type | Description |
|---|---|---|
| `order_id` | Integer | Order identifier; duplicates deliberately injected |
| `customer_id` | Integer | Customer reference |
| `restaurant_id` | Integer | Restaurant reference |
| `order_ts` | Datetime/string | Order timestamp; two input formats |
| `city` | String | Delivery city |
| `items` | Integer | Basket item count |
| `order_value_inr` | Number/string | Order value in INR |
| `distance_km` | Float | Delivery distance in km |
| `prep_time_min` | Float | Preparation time in minutes |
| `rider_load` | Integer | Rider workload |
| `weather` | String | clear, rain, heavy_rain, or encoded missing NA |
| `payment_mode` | String | upi, card, cod or wallet |
| `promo_used` | 0/1 | Promotion used |
| `delivery_time_min` | Float | Delivery-time target in minutes |
| `cancelled` | 0/1 | Cancellation target |
| `refund_issued` | 0/1 | Refund outcome, excluded from predictive features |

### Known source-data quality issues

- 400 exact duplicate order rows.
- 25 zero-item rows and 15 negative-distance rows.
- Missing `distance_km` (~4%), `prep_time_min` (~3%), and `rider_load` (~3%).
- 240 weather entries encoded as text `NA`.
- Two date formats: `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`.
- City case, whitespace and `Bangalore`/`Bengaluru` variants.
- Text-formatted values such as `INR 1,250`.
- 120 injected extreme-basket anomalies are retained for anomaly analysis.

### Dataset statistics

| Measure | Value |
|---|---:|
| Restaurants | 240 |
| Customers | 1,800 |
| Unique orders | 12,000 |
| Cleaned orders | 11,960 |
| Training / test | 9,568 / 2,392 |
| Cancellation rate before dirt | 6.53% |
| Rating-panel users with interactions | 2,996 |
| Restaurants in rating panel | 80 |
| Rating matrix sparsity | 91.79% |
| Ticket categories | 6 |
| Help-centre policies | 18 |
| Golden retrieval questions | 16 |

## Repository layout

```text
.

.
├── README.md
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
│
├── data/
│   ├── generate_data.py
│   ├── restaurants.csv
│   ├── customers.csv
│   ├── orders.csv
│   ├── anomaly_truth.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── help_center.json
│   ├── golden_set.json
│   ├── train.csv
│   ├── test.csv
│   ├── train_imputed.csv
│   ├── test_imputed.csv
│   └── oos_questions.json
│
├── src/
│   ├── __init__.py
│   ├── cleaning.py
│   ├── features.py
│   ├── model_utils.py
│   ├── retrieval.py
│   └── support_assistant.py
│
├── scripts/
│   ├── partA_clean_and_audit.py
│   ├── partB_eta.py
│   ├── partB_cancel.py
│   ├── partB_neural.py
│   ├── partC_customer_intelligence.py
│   ├── partD_build_index.py
│   ├── partD_support_assistant.py
│   └── partE_serving_and_responsible_ai.py
│
├── reports/
│   ├── partA_data_audit.md
│   ├── partB_eta_model.md
│   ├── partB_cancel_risk.md
│   ├── partB_neural_challenger.md
│   ├── partC_customer_intelligence.md
│   ├── partD_support_assistant.md
│   └── partE_serving_and_responsible_ai.md
│
├── experiments/
│   └── experiment_log.csv
│
├── models/
│   ├── eta_pipeline.joblib
│   ├── cancel_pipeline.joblib
│   ├── cancel_threshold.json
│   └── cancel_mlp.pt
│
├── prompts/
│   ├── triage_zero_shot.txt
│   ├── triage_few_shot.txt
│   ├── rag_answer.txt
│   └── judge_rubric.txt
│
├── app/
│   ├── __init__.py
│   └── main.py
│
├── guardrails/
│   ├── __init__.py
│   ├── input_guard.py
│   └── output_guard.py
│
├── mlops/
│   ├── __init__.py
│   ├── pipeline_gates.py
│   ├── monitoring.py
│   └── drift.py
│
├── tests/
│   └── api_checks.py
│
├── docs/
│   ├── verification_log.md
│   ├── model_card_eta.md
│   ├── model_card_cancel_risk.md
│   └── decisions.md
│
├── logs/
│
└── chroma_store/
```

The tree describes the intended project layout. Check it against the actual committed files before submission. Runtime `logs/predictions.jsonl` and `chroma_store/` are ignored by Git and regenerated locally.

## Reports and model artifacts

| Artifact | Purpose |
|---|---|
| [`reports/partA_data_audit.md`](reports/partA_data_audit.md) | Data cleaning, statistics and hypothesis tests |
| [`reports/partB_eta_model.md`](reports/partB_eta_model.md) | ETA model selection and residuals |
| [`reports/partB_cancel_risk.md`](reports/partB_cancel_risk.md) | Cancellation classification and cost threshold |
| [`reports/partB_neural_challenger.md`](reports/partB_neural_challenger.md) | Neural challenger evaluation |
| [`reports/partC_customer_intelligence.md`](reports/partC_customer_intelligence.md) | Segmentation, anomaly detection, recommendations |
| [`reports/partD_support_assistant.md`](reports/partD_support_assistant.md) | Triage, retrieval, guardrails and judge results |
| [`reports/partE_serving_and_responsible_ai.md`](reports/partE_serving_and_responsible_ai.md) | API, drift, fairness and oversight |

Saved models: `models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json`, and `models/cancel_mlp.pt`. Each model binary must be under **25 MB**. Never load joblib artifacts from untrusted sources.

## Deployment and responsible AI

- **Release gates:** normal run passed; deliberately constant `items` feature was correctly rejected.
- **Fairness:** city selection ratio 0.7304 is below the 0.80 review threshold; investigate city-level TPR/FPR and small positive counts.
- **Monitoring:** logs include timestamp, model version, endpoint, prediction, confidence and latency, but no raw requests or customer identifiers.
- **Docker:** `Dockerfile` is provided, but the local Docker CLI was unavailable; no successful container build is claimed.
- **Compatibility:** align the runtime scikit-learn version with the training artifacts and rerun API equality checks.
- **Version control:** verify genuine commit history against the assignment's 12-commit/eight-day requirement; do not backdate commits.

See [`docs/verification_log.md`](docs/verification_log.md), [`docs/model_card_eta.md`](docs/model_card_eta.md), [`docs/model_card_cancel_risk.md`](docs/model_card_cancel_risk.md) and [`docs/decisions.md`](docs/decisions.md) for evidence and decisions.
