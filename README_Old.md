# Repository Layout

The repository must follow the structure below exactly. All paths are relative to the repository root.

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
│   ├── preprocessing.py
│   ├── modeling.py
│   └── rag.py
│
├── scripts/
│   ├── partA_data_audit.py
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

# Reproducibility Rules

All scripts must:

- Read and write files using repository-root-relative paths.
- Be executed from the repository root.
- Use a fixed random seed of `42`.
- Print all metrics quoted in the corresponding report.
- Import modules using repository-root package imports.

The synthetic data generator is the only exception and uses seed `2026`.

Example execution:

```bash
PYTHONPATH=. python scripts/partA_data_audit.py
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python scripts/partB_cancel.py
PYTHONPATH=. python scripts/partB_neural.py
PYTHONPATH=. python scripts/partC_customer_intelligence.py
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_support_assistant.py
PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py
```
# Generated Artifacts

## Models

| File | Purpose |
|--------|----------|
| eta_pipeline.joblib | Delivery ETA prediction model |
| cancel_pipeline.joblib | Cancellation risk prediction pipeline |
| cancel_threshold.json | Decision threshold configuration |
| cancel_mlp.pt | Neural-network challenger model |

All model files must remain below 25 MB.

## Reports

Each analysis stage produces a corresponding report:

| Report | Description |
|---------|-------------|
| partA_data_audit.md | Data quality assessment |
| partB_eta_model.md | ETA prediction model evaluation |
| partB_cancel_risk.md | Cancellation prediction evaluation |
| partB_neural_challenger.md | Neural network challenger comparison |
| partC_customer_intelligence.md | Customer clustering and intelligence |
| partD_support_assistant.md | Retrieval and ticket-support evaluation |
| partE_serving_and_responsible_ai.md | API, monitoring, drift, and responsible AI evaluation |

# End-to-End Reproduction

| Step | Command | Expected Output |
|--------|---------|---------|
| 1 | `python data/generate_data.py` | Dataset generated successfully |
| 2 | `PYTHONPATH=. python scripts/partA_data_audit.py` | Data audit complete |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | ETA model trained and evaluated |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | Cancellation model trained and evaluated |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | Neural challenger trained |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | Customer intelligence report generated |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | Chroma index built |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` | RAG evaluation complete |
| 9 | `PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py` | Serving and monitoring checks complete |
| 10 | `PYTHONPATH=. python app/main.py` | API started |
```

Replace the "Expected Output" text with the exact one-line messages printed by your implementations.
# Data set Generated with script "generate_data.py" 
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16

# Project title and description
Capstone Project — Zomato Order Intelligence Platform: Delivery-Time, Cancellation-Risk and Support-Assistant System

# Problem statement
A food-delivery platform at this scale handles thousands of orders every hour, and each order triggers a chain of decisions in well under a second: how long the food will take to reach the customer, whether the order is likely to fall apart before it is delivered, which restaurants to show, and how a worried customer gets an answer when something goes wrong. The Order Intelligence team that owns these decisions wants a single, reproducible, production-minded system rather than a collection of notebooks. You have joined that team as a machine-learning engineer for a 20-day sprint (1 December 2026 to 20 December 2026).

Your sprint produces one repository that contains the whole system end to end: a cleaned and audited order dataset; a delivery-time (ETA) regression model; a cancellation-risk classifier that deals with a rare positive class and with business costs, and a neural-network challenger to it; customer segmentation, anomaly detection and a restaurant recommender; an LLM-powered support assistant that triages tickets and answers policy questions from a help-centre corpus with retrieval and guardrails; and a served, containerised, monitored, fairness-checked API around all of it. The five Parts below are stages of building this one system. Later Parts consume the outputs of earlier Parts, so do them in order.

# Dataset description
All dataset files are generated from a deterministic script:
python data/generate_data.py

The script must be executed from the repository root and creates the following files under data/:

**CSV Files**
restaurants.csv
customers.csv
orders.csv
anomaly_truth.csv
interactions.csv
tickets.csv

**JSON Files**
help_center.json
golden_set.json

**Requirements:**
Python 3.x
NumPy
pandas

Random seed: 2026
The generated dataset is deterministic.

---

# Dataset Summary 

```markdown 
## Dataset Summary 
| File | Description | 
|--------|-------------| 
| restaurants.csv | Restaurant master data with cuisine, rating, preparation time and price tier | 
| customers.csv | Customer features and behavioral attributes | 
| orders.csv | Order-level transactional dataset containing delivery, payment and cancellation information | 
| anomaly_truth.csv | Ground-truth anomalous order IDs | 
| interactions.csv | User–restaurant ratings matrix for recommendation tasks | 
| tickets.csv | Customer support tickets with category labels | 
| help_center.json | Help-center policy knowledge base | 
| golden_set.json | Evaluation set for retrieval tasks |

## orders.csv Data Dictionary

| Column | Type | Description |
|----------|-----------|-------------|
| order_id | integer | Unique order identifier |
| customer_id | integer | Customer identifier |
| restaurant_id | integer | Restaurant identifier |
| order_ts | datetime/string | Timestamp of order placement |
| city | string | City where order was placed |
| items | integer | Number of ordered items |
| order_value_inr | numeric/string | Order value in INR |
| distance_km | float | Delivery distance in kilometers |
| prep_time_min | float | Restaurant preparation time |
| rider_load | integer | Rider workload at assignment |
| weather | string | Weather condition |
| payment_mode | string | Payment method |
| promo_used | integer | Whether a promotion was used |
| delivery_time_min | float | Delivery duration |
| cancelled | integer | Cancellation flag (0/1) |
| refund_issued | integer | Refund issued flag (0/1) |

## restaurants.csv

| Column | Description |
|----------|-------------|
| restaurant_id | Restaurant identifier |
| cuisine | Primary cuisine |
| rating | Restaurant rating |
| avg_prep_min | Average preparation time |
| price_tier | Price category (1–3) |

## customers.csv

| Column | Description |
|---------|-------------|
| customer_id | Customer identifier |
| city | Customer city |
| monthly_orders | Average monthly order volume |
| avg_order_value_inr | Average order value |
| promo_share | Fraction of orders using promotions |
| late_night_share | Fraction of late-night orders |

## anomaly_truth.csv

Contains one column:

- order_id

Lists all injected anomalous orders.

## interactions.csv

| Column | Description |
|----------|-----------|
| user_id | Recommendation-system user identifier |
| restaurant_id | Restaurant identifier |
| rating | Explicit rating (1–5) |

## tickets.csv

| Column | Description |
|---------|-------------|
| ticket_id | Ticket identifier |
| text | Ticket text |
| category | Ground-truth category |

## help_center.json

Fields:
- doc_id
- text

Contains 18 support-policy documents.

## golden_set.json

Fields:
- question
- expected_doc_id

Contains evaluation questions for retrieval testing.

## Known Data Quality Issues

The orders dataset intentionally contains realistic data-quality problems:

- 400 exact duplicate rows
- 25 orders with zero items
- 15 orders with negative delivery distance
- Missing values in:
  - distance_km
  - rider_load
  - prep_time_min
- Weather missing values encoded as `"NA"`
- Mixed timestamp formats:
  - YYYY-MM-DD HH:MM
  - DD/MM/YYYY HH:MM
- Inconsistent city naming:
  - Bengaluru / Bangalore
  - upper-case
  - lower-case
  - leading/trailing spaces
- order_value_inr may be stored as:
  - numeric values
  - formatted strings such as `INR 1,250`

## Dataset Statistics

| Dataset | Records |
|----------|---------|
| Restaurants | 240 |
| Customers | 1,800 |
| Orders | 12,400 |
| Unique Orders | 12,000 |
| Duplicate Orders | 400 |
| Injected Anomalies | 120 |
| Support Tickets | 600 |
| Help Center Documents | 18 |
| Golden Questions | 16 |
| Restaurants in Interactions | 80 |
| Ratings Records | 19,694 |

Cancellation rate (clean orders): 6.53%

# Steps to reproduce (load data → preprocess → train → evaluate)
# Installation instructions (required software)
# Model performance results
# Author information

# Dataset

## Overview

This project uses a synthetic Zomato-style order intelligence dataset generated entirely from a deterministic Python script. The data supports multiple analytics and machine learning tasks, including:

- Data cleaning and preprocessing
- Exploratory data analysis (EDA)
- Customer segmentation
- Delivery-time prediction
- Cancellation prediction
- Anomaly detection
- Recommendation systems
- Support-ticket classification
- Retrieval-Augmented Generation (RAG) evaluation

The dataset is generated with a fixed random seed (`2026`) and is reproducible across environments that use NumPy and pandas.

---

## Dataset Generation

All dataset files are generated using:

```bash
python data/generate_data.py
```

Run the command from the repository root.

The script creates all output files inside the `data/` directory and should be committed together with all generated outputs.

### Requirements

- Python 3.x
- NumPy
- pandas

### Determinism

The generator uses:

```python
rng = np.random.default_rng(2026)
```

and therefore produces deterministic output.

---

## Generated Files

### CSV Files

| File | Description |
|--------|-------------|
| restaurants.csv | Restaurant master data including cuisine, rating, preparation time, and pricing tier |
| customers.csv | Customer demographics and behavioral features |
| orders.csv | Main order transaction dataset containing intentionally injected data-quality issues |
| anomaly_truth.csv | Ground-truth anomalous order IDs |
| interactions.csv | User–restaurant ratings matrix for recommendation-system experiments |
| tickets.csv | Customer support tickets with category labels |

### JSON Files

| File | Description |
|--------|-------------|
| help_center.json | Knowledge-base articles representing help-center policies |
| golden_set.json | Ground-truth retrieval evaluation dataset |

---

# Dataset Statistics

The following statistics are produced by the generator.

| Dataset | Records |
|----------|----------|
| Restaurants | 240 |
| Customers | 1,800 |
| Orders (raw) | 12,400 |
| Unique Orders | 12,000 |
| Exact Duplicate Orders | 400 |
| Injected Anomalies | 120 |
| User–Restaurant Interactions | 19,694 |
| Recommendation Users | 2,996 active users |
| Restaurants in Ratings Panel | 80 |
| Support Tickets | 600 |
| Help-Center Documents | 18 |
| Golden Retrieval Questions | 16 |

Additional characteristics:

- Cancellation rate of clean orders: approximately **6.53%**
- Recommendation matrix sparsity: approximately **91.8%**
- Ticket categories: **6**
- Anomaly labels available for **120 injected orders**

If results differ slightly because of NumPy or pandas version changes, use the values produced by your local execution in all reports. The structural properties of the dataset remain fixed.

---

# orders.csv Data Dictionary

| Column | Type | Description |
|----------|----------|-------------|
| order_id | Integer | Unique order identifier |
| customer_id | Integer | Customer identifier |
| restaurant_id | Integer | Restaurant identifier |
| order_ts | Datetime/String | Order timestamp |
| city | String | City where the order was placed |
| items | Integer | Number of ordered items |
| order_value_inr | Numeric/String | Order value in Indian Rupees |
| distance_km | Float | Delivery distance in kilometers |
| prep_time_min | Float | Restaurant preparation time in minutes |
| rider_load | Integer | Number of active orders assigned to the rider |
| weather | String | Weather condition during delivery |
| payment_mode | String | Payment method used |
| promo_used | Integer (0/1) | Whether a promotion code was applied |
| delivery_time_min | Float | Actual delivery duration in minutes |
| cancelled | Integer (0/1) | Order cancellation indicator |
| refund_issued | Integer (0/1) | Refund indicator |

---

# restaurants.csv

Restaurant-level attributes.

| Column | Description |
|----------|-------------|
| restaurant_id | Unique restaurant identifier |
| cuisine | Primary cuisine category |
| rating | Customer rating |
| avg_prep_min | Average preparation time in minutes |
| price_tier | Price tier (1 = budget, 3 = premium) |

Total records: **240**

---

# customers.csv

Customer profile and behavioral features.

| Column | Description |
|----------|-------------|
| customer_id | Unique customer identifier |
| city | Customer city |
| monthly_orders | Estimated monthly order frequency |
| avg_order_value_inr | Average order value |
| promo_share | Share of orders using promotions |
| late_night_share | Share of late-night orders |

Total records: **1,800**

Three latent customer segments are embedded in the data through differing purchase frequency, basket size, promotion usage, and late-night ordering behavior.

---

# anomaly_truth.csv

Ground-truth anomaly labels.

| Column | Description |
|----------|-------------|
| order_id | Order identified as anomalous |

The generator injects **120 anomalous orders** characterized primarily by unusually large basket sizes and extreme order values.

This file should only be used for evaluation and not during unsupervised anomaly-detection training.

---

# interactions.csv

Explicit user-rating dataset for recommendation-system tasks.

| Column | Description |
|----------|-------------|
| user_id | Recommendation user identifier |
| restaurant_id | Restaurant identifier |
| rating | Explicit rating (1–5) |

Important:

- `user_id` is independent from `customer_id`.
- Ratings are generated from hidden customer taste groups.
- Only the first 80 restaurants participate in this recommendation dataset.
- The matrix is intentionally sparse (~91.8%).

Possible use cases:

- Collaborative filtering
- Matrix factorization
- Implicit/explicit recommendation evaluation
- User segmentation

---

# tickets.csv

Customer-support text classification dataset.

| Column | Description |
|----------|-------------|
| ticket_id | Ticket identifier |
| text | Customer complaint text |
| category | Ground-truth support category |

Supported categories:

1. delivery_delay
2. refund
3. wrong_item
4. payment_failure
5. food_quality
6. account

The dataset contains **600 labeled tickets** and is suitable for NLP classification experiments.

---

# help_center.json

Knowledge-base corpus used for retrieval and RAG experiments.

Schema:

```json
[
  {
    "doc_id": "ZPOL-RF-01",
    "text": "Refunds for wrong or missing items..."
  }
]
```

Characteristics:

- 18 policy documents
- Human-readable policy statements
- Unique document identifiers
- Suitable for semantic search and vector-database experiments

---

# golden_set.json

Evaluation dataset for retrieval systems.

Schema:

```json
[
  {
    "question": "I never received the paneer roll I paid for, can I get compensated?",
    "expected_doc_id": "ZPOL-RF-01"
  }
]
```

Characteristics:

- 16 evaluation questions
- Ground-truth document mapping
- Designed for retrieval benchmarking
- Useful for evaluating BM25, embedding search, hybrid retrieval, and RAG pipelines

---

# Intentional Data Quality Issues

The `orders.csv` dataset contains deliberately injected quality issues to simulate real production data.

### Duplicate Records

- 400 exact duplicate rows

### Missing Values

Missing values are introduced in:

- distance_km (~4%)
- rider_load (~3%)
- prep_time_min (~3%)

### Invalid Values

- 25 orders contain `items = 0`
- 15 orders contain `distance_km = -1`

### Date Format Inconsistency

Mixed timestamp formats:

```text
2026-03-14 18:25
14/03/2026 18:25
```

### Text Formatting Inconsistency

City names may appear as:

```text
Bengaluru
BANGALURU
bengaluru
 Bangalore
 Bengaluru
```

### Numeric Fields Stored as Text

Examples:

```text
1250
INR 1,250
INR 18,750
```

### Encoded Missing Weather Values

Missing weather data is represented as:

```text
NA
```

instead of a proper null value.

---

# Modeling Notes

Several columns intentionally create realistic machine-learning challenges.

### Cancellation Prediction

Target column:

```text
cancelled
```

Class imbalance exists because cancellations occur in only about 6.5% of orders.

### Delivery-Time Prediction

Target column:

```text
delivery_time_min
```

Key drivers include:

- distance_km
- prep_time_min
- rider_load
- weather
- order hour effects

### Anomaly Detection

Ground truth:

```text
anomaly_truth.csv
```

Contains 120 synthetically injected abnormal orders.

### Recommendation Systems

Data source:

```text
interactions.csv
```

Suitable for collaborative filtering and matrix-factorization methods.

### Ticket Classification

Data source:

```text
tickets.csv
```

A multiclass NLP classification problem with six support categories.

### Retrieval-Augmented Generation (RAG)

Data sources:

```text
help_center.json
golden_set.json
```

The help-center corpus acts as a knowledge base, while the golden set provides retrieval evaluation queries and expected document identifiers.

---

# Reproducibility

To regenerate all files:

```bash
python data/generate_data.py
```

The generator should be committed unchanged, together with every generated CSV and JSON output file.

# Part B: Predictive Modelling

Part B consumes the untouched Part A `data/train.csv` and `data/test.csv`. All feature learning, model selection, early stopping and threshold selection use training data only. The test set is evaluated only after each stage's choices are fixed.

## Reproduction order

```bash
python -m pip install -r requirements.txt
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python scripts/partB_cancel.py
PYTHONPATH=. python scripts/partB_neural.py
```

On Windows PowerShell, set the repository import path first:

```powershell
$env:PYTHONPATH="."
python scripts\partB_eta.py
python scripts\partB_cancel.py
python scripts\partB_neural.py
```

## Part B inputs and outputs

| Stage | Inputs | Outputs |
|---|---|---|
| ETA regression | `train.csv`, `test.csv`, `restaurants.csv` | `eta_pipeline.joblib`, `partB_eta_model.md`, `experiment_log.csv` |
| Cancellation risk | Same split and restaurant file | `cancel_pipeline.joblib`, `cancel_threshold.json`, `partB_cancel_risk.md` |
| Neural challenger | Same split and fitted Stage 2 preprocessing | `cancel_mlp.pt`, `partB_neural_challenger.md` |

## Modelling data dictionary

| Field | Role in Part B |
|---|---|
| `delivery_time_min` | Stage 1 regression target; Stage 2 leakage exclusion |
| `cancelled` | Stage 2 and Stage 3 positive-class target |
| `refund_issued` | Excluded post-outcome leakage feature |
| `order_id` | Excluded identifier |
| `customer_id` | Excluded high-cardinality identity |
| `restaurant_id` | Converted to training-only frequency and joined restaurant attributes |
| `order_ts` | Converted to hour, peak flag, sine and cosine |
| `distance_km` | Numeric input, interaction with rain, and distance band |
| `prep_time_min` | Retained under the assumption that a live restaurant estimate is available |
| `rider_load` | Retained under the assumption that dispatch load is available |
| `city`, `weather`, `payment_mode`, `cuisine` | One-hot encoded categorical inputs |
| `items`, `order_value_inr`, `promo_used` | Order-time numeric inputs |
| `rating`, `avg_prep_min`, `price_tier` | Joined from `restaurants.csv` |

# Part C: Customer segmentation, anomaly detection and restaurant recommendation
# Repository Layout

The repository must follow the structure below exactly. All paths are relative to the repository root.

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
│   ├── preprocessing.py
│   ├── modeling.py
│   └── rag.py
│
├── scripts/
│   ├── partA_data_audit.py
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

# Reproducibility Rules

All scripts must:

- Read and write files using repository-root-relative paths.
- Be executed from the repository root.
- Use a fixed random seed of `42`.
- Print all metrics quoted in the corresponding report.
- Import modules using repository-root package imports.

The synthetic data generator is the only exception and uses seed `2026`.

Example execution:

```bash
PYTHONPATH=. python scripts/partA_data_audit.py
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python scripts/partB_cancel.py
PYTHONPATH=. python scripts/partB_neural.py
PYTHONPATH=. python scripts/partC_customer_intelligence.py
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_support_assistant.py
PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py
```
# Generated Artifacts

## Models

| File | Purpose |
|--------|----------|
| eta_pipeline.joblib | Delivery ETA prediction model |
| cancel_pipeline.joblib | Cancellation risk prediction pipeline |
| cancel_threshold.json | Decision threshold configuration |
| cancel_mlp.pt | Neural-network challenger model |

All model files must remain below 25 MB.

## Reports

Each analysis stage produces a corresponding report:

| Report | Description |
|---------|-------------|
| partA_data_audit.md | Data quality assessment |
| partB_eta_model.md | ETA prediction model evaluation |
| partB_cancel_risk.md | Cancellation prediction evaluation |
| partB_neural_challenger.md | Neural network challenger comparison |
| partC_customer_intelligence.md | Customer clustering and intelligence |
| partD_support_assistant.md | Retrieval and ticket-support evaluation |
| partE_serving_and_responsible_ai.md | API, monitoring, drift, and responsible AI evaluation |

# End-to-End Reproduction

| Step | Command | Expected Output |
|--------|---------|---------|
| 1 | `python data/generate_data.py` | Dataset generated successfully |
| 2 | `PYTHONPATH=. python scripts/partA_data_audit.py` | Data audit complete |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | ETA model trained and evaluated |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | Cancellation model trained and evaluated |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | Neural challenger trained |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | Customer intelligence report generated |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | Chroma index built |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` | RAG evaluation complete |
| 9 | `PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py` | Serving and monitoring checks complete |
| 10 | `PYTHONPATH=. python app/main.py` | API started |
```

Replace the "Expected Output" text with the exact one-line messages printed by your implementations.
# Data set Generated with script "generate_data.py" 
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16

# Project title and description
Capstone Project — Zomato Order Intelligence Platform: Delivery-Time, Cancellation-Risk and Support-Assistant System

# Problem statement
A food-delivery platform at this scale handles thousands of orders every hour, and each order triggers a chain of decisions in well under a second: how long the food will take to reach the customer, whether the order is likely to fall apart before it is delivered, which restaurants to show, and how a worried customer gets an answer when something goes wrong. The Order Intelligence team that owns these decisions wants a single, reproducible, production-minded system rather than a collection of notebooks. You have joined that team as a machine-learning engineer for a 20-day sprint (1 December 2026 to 20 December 2026).

Your sprint produces one repository that contains the whole system end to end: a cleaned and audited order dataset; a delivery-time (ETA) regression model; a cancellation-risk classifier that deals with a rare positive class and with business costs, and a neural-network challenger to it; customer segmentation, anomaly detection and a restaurant recommender; an LLM-powered support assistant that triages tickets and answers policy questions from a help-centre corpus with retrieval and guardrails; and a served, containerised, monitored, fairness-checked API around all of it. The five Parts below are stages of building this one system. Later Parts consume the outputs of earlier Parts, so do them in order.

# Dataset description
All dataset files are generated from a deterministic script:
python data/generate_data.py

The script must be executed from the repository root and creates the following files under data/:

**CSV Files**
restaurants.csv
customers.csv
orders.csv
anomaly_truth.csv
interactions.csv
tickets.csv

**JSON Files**
help_center.json
golden_set.json

**Requirements:**
Python 3.x
NumPy
pandas

Random seed: 2026
The generated dataset is deterministic.

---

# Dataset Summary 

```markdown 
## Dataset Summary 
| File | Description | 
|--------|-------------| 
| restaurants.csv | Restaurant master data with cuisine, rating, preparation time and price tier | 
| customers.csv | Customer features and behavioral attributes | 
| orders.csv | Order-level transactional dataset containing delivery, payment and cancellation information | 
| anomaly_truth.csv | Ground-truth anomalous order IDs | 
| interactions.csv | User–restaurant ratings matrix for recommendation tasks | 
| tickets.csv | Customer support tickets with category labels | 
| help_center.json | Help-center policy knowledge base | 
| golden_set.json | Evaluation set for retrieval tasks |

## orders.csv Data Dictionary

| Column | Type | Description |
|----------|-----------|-------------|
| order_id | integer | Unique order identifier |
| customer_id | integer | Customer identifier |
| restaurant_id | integer | Restaurant identifier |
| order_ts | datetime/string | Timestamp of order placement |
| city | string | City where order was placed |
| items | integer | Number of ordered items |
| order_value_inr | numeric/string | Order value in INR |
| distance_km | float | Delivery distance in kilometers |
| prep_time_min | float | Restaurant preparation time |
| rider_load | integer | Rider workload at assignment |
| weather | string | Weather condition |
| payment_mode | string | Payment method |
| promo_used | integer | Whether a promotion was used |
| delivery_time_min | float | Delivery duration |
| cancelled | integer | Cancellation flag (0/1) |
| refund_issued | integer | Refund issued flag (0/1) |

## restaurants.csv

| Column | Description |
|----------|-------------|
| restaurant_id | Restaurant identifier |
| cuisine | Primary cuisine |
| rating | Restaurant rating |
| avg_prep_min | Average preparation time |
| price_tier | Price category (1–3) |

## customers.csv

| Column | Description |
|---------|-------------|
| customer_id | Customer identifier |
| city | Customer city |
| monthly_orders | Average monthly order volume |
| avg_order_value_inr | Average order value |
| promo_share | Fraction of orders using promotions |
| late_night_share | Fraction of late-night orders |

## anomaly_truth.csv

Contains one column:

- order_id

Lists all injected anomalous orders.

## interactions.csv

| Column | Description |
|----------|-----------|
| user_id | Recommendation-system user identifier |
| restaurant_id | Restaurant identifier |
| rating | Explicit rating (1–5) |

## tickets.csv

| Column | Description |
|---------|-------------|
| ticket_id | Ticket identifier |
| text | Ticket text |
| category | Ground-truth category |

## help_center.json

Fields:
- doc_id
- text

Contains 18 support-policy documents.

## golden_set.json

Fields:
- question
- expected_doc_id

Contains evaluation questions for retrieval testing.

## Known Data Quality Issues

The orders dataset intentionally contains realistic data-quality problems:

- 400 exact duplicate rows
- 25 orders with zero items
- 15 orders with negative delivery distance
- Missing values in:
  - distance_km
  - rider_load
  - prep_time_min
- Weather missing values encoded as `"NA"`
- Mixed timestamp formats:
  - YYYY-MM-DD HH:MM
  - DD/MM/YYYY HH:MM
- Inconsistent city naming:
  - Bengaluru / Bangalore
  - upper-case
  - lower-case
  - leading/trailing spaces
- order_value_inr may be stored as:
  - numeric values
  - formatted strings such as `INR 1,250`

## Dataset Statistics

| Dataset | Records |
|----------|---------|
| Restaurants | 240 |
| Customers | 1,800 |
| Orders | 12,400 |
| Unique Orders | 12,000 |
| Duplicate Orders | 400 |
| Injected Anomalies | 120 |
| Support Tickets | 600 |
| Help Center Documents | 18 |
| Golden Questions | 16 |
| Restaurants in Interactions | 80 |
| Ratings Records | 19,694 |

Cancellation rate (clean orders): 6.53%

# Steps to reproduce (load data → preprocess → train → evaluate)
# Installation instructions (required software)
# Model performance results
# Author information

# Dataset

## Overview

This project uses a synthetic Zomato-style order intelligence dataset generated entirely from a deterministic Python script. The data supports multiple analytics and machine learning tasks, including:

- Data cleaning and preprocessing
- Exploratory data analysis (EDA)
- Customer segmentation
- Delivery-time prediction
- Cancellation prediction
- Anomaly detection
- Recommendation systems
- Support-ticket classification
- Retrieval-Augmented Generation (RAG) evaluation

The dataset is generated with a fixed random seed (`2026`) and is reproducible across environments that use NumPy and pandas.

---

## Dataset Generation

All dataset files are generated using:

```bash
python data/generate_data.py
```

Run the command from the repository root.

The script creates all output files inside the `data/` directory and should be committed together with all generated outputs.

### Requirements

- Python 3.x
- NumPy
- pandas

### Determinism

The generator uses:

```python
rng = np.random.default_rng(2026)
```

and therefore produces deterministic output.

---

## Generated Files

### CSV Files

| File | Description |
|--------|-------------|
| restaurants.csv | Restaurant master data including cuisine, rating, preparation time, and pricing tier |
| customers.csv | Customer demographics and behavioral features |
| orders.csv | Main order transaction dataset containing intentionally injected data-quality issues |
| anomaly_truth.csv | Ground-truth anomalous order IDs |
| interactions.csv | User–restaurant ratings matrix for recommendation-system experiments |
| tickets.csv | Customer support tickets with category labels |

### JSON Files

| File | Description |
|--------|-------------|
| help_center.json | Knowledge-base articles representing help-center policies |
| golden_set.json | Ground-truth retrieval evaluation dataset |

---

# Dataset Statistics

The following statistics are produced by the generator.

| Dataset | Records |
|----------|----------|
| Restaurants | 240 |
| Customers | 1,800 |
| Orders (raw) | 12,400 |
| Unique Orders | 12,000 |
| Exact Duplicate Orders | 400 |
| Injected Anomalies | 120 |
| User–Restaurant Interactions | 19,694 |
| Recommendation Users | 2,996 active users |
| Restaurants in Ratings Panel | 80 |
| Support Tickets | 600 |
| Help-Center Documents | 18 |
| Golden Retrieval Questions | 16 |

Additional characteristics:

- Cancellation rate of clean orders: approximately **6.53%**
- Recommendation matrix sparsity: approximately **91.8%**
- Ticket categories: **6**
- Anomaly labels available for **120 injected orders**

If results differ slightly because of NumPy or pandas version changes, use the values produced by your local execution in all reports. The structural properties of the dataset remain fixed.

---

# orders.csv Data Dictionary

| Column | Type | Description |
|----------|----------|-------------|
| order_id | Integer | Unique order identifier |
| customer_id | Integer | Customer identifier |
| restaurant_id | Integer | Restaurant identifier |
| order_ts | Datetime/String | Order timestamp |
| city | String | City where the order was placed |
| items | Integer | Number of ordered items |
| order_value_inr | Numeric/String | Order value in Indian Rupees |
| distance_km | Float | Delivery distance in kilometers |
| prep_time_min | Float | Restaurant preparation time in minutes |
| rider_load | Integer | Number of active orders assigned to the rider |
| weather | String | Weather condition during delivery |
| payment_mode | String | Payment method used |
| promo_used | Integer (0/1) | Whether a promotion code was applied |
| delivery_time_min | Float | Actual delivery duration in minutes |
| cancelled | Integer (0/1) | Order cancellation indicator |
| refund_issued | Integer (0/1) | Refund indicator |

---

# restaurants.csv

Restaurant-level attributes.

| Column | Description |
|----------|-------------|
| restaurant_id | Unique restaurant identifier |
| cuisine | Primary cuisine category |
| rating | Customer rating |
| avg_prep_min | Average preparation time in minutes |
| price_tier | Price tier (1 = budget, 3 = premium) |

Total records: **240**

---

# customers.csv

Customer profile and behavioral features.

| Column | Description |
|----------|-------------|
| customer_id | Unique customer identifier |
| city | Customer city |
| monthly_orders | Estimated monthly order frequency |
| avg_order_value_inr | Average order value |
| promo_share | Share of orders using promotions |
| late_night_share | Share of late-night orders |

Total records: **1,800**

Three latent customer segments are embedded in the data through differing purchase frequency, basket size, promotion usage, and late-night ordering behavior.

---

# anomaly_truth.csv

Ground-truth anomaly labels.

| Column | Description |
|----------|-------------|
| order_id | Order identified as anomalous |

The generator injects **120 anomalous orders** characterized primarily by unusually large basket sizes and extreme order values.

This file should only be used for evaluation and not during unsupervised anomaly-detection training.

---

# interactions.csv

Explicit user-rating dataset for recommendation-system tasks.

| Column | Description |
|----------|-------------|
| user_id | Recommendation user identifier |
| restaurant_id | Restaurant identifier |
| rating | Explicit rating (1–5) |

Important:

- `user_id` is independent from `customer_id`.
- Ratings are generated from hidden customer taste groups.
- Only the first 80 restaurants participate in this recommendation dataset.
- The matrix is intentionally sparse (~91.8%).

Possible use cases:

- Collaborative filtering
- Matrix factorization
- Implicit/explicit recommendation evaluation
- User segmentation

---

# tickets.csv

Customer-support text classification dataset.

| Column | Description |
|----------|-------------|
| ticket_id | Ticket identifier |
| text | Customer complaint text |
| category | Ground-truth support category |

Supported categories:

1. delivery_delay
2. refund
3. wrong_item
4. payment_failure
5. food_quality
6. account

The dataset contains **600 labeled tickets** and is suitable for NLP classification experiments.

---

# help_center.json

Knowledge-base corpus used for retrieval and RAG experiments.

Schema:

```json
[
  {
    "doc_id": "ZPOL-RF-01",
    "text": "Refunds for wrong or missing items..."
  }
]
```

Characteristics:

- 18 policy documents
- Human-readable policy statements
- Unique document identifiers
- Suitable for semantic search and vector-database experiments

---

# golden_set.json

Evaluation dataset for retrieval systems.

Schema:

```json
[
  {
    "question": "I never received the paneer roll I paid for, can I get compensated?",
    "expected_doc_id": "ZPOL-RF-01"
  }
]
```

Characteristics:

- 16 evaluation questions
- Ground-truth document mapping
- Designed for retrieval benchmarking
- Useful for evaluating BM25, embedding search, hybrid retrieval, and RAG pipelines

---

# Intentional Data Quality Issues

The `orders.csv` dataset contains deliberately injected quality issues to simulate real production data.

### Duplicate Records

- 400 exact duplicate rows

### Missing Values

Missing values are introduced in:

- distance_km (~4%)
- rider_load (~3%)
- prep_time_min (~3%)

### Invalid Values

- 25 orders contain `items = 0`
- 15 orders contain `distance_km = -1`

### Date Format Inconsistency

Mixed timestamp formats:

```text
2026-03-14 18:25
14/03/2026 18:25
```

### Text Formatting Inconsistency

City names may appear as:

```text
Bengaluru
BANGALURU
bengaluru
 Bangalore
 Bengaluru
```

### Numeric Fields Stored as Text

Examples:

```text
1250
INR 1,250
INR 18,750
```

### Encoded Missing Weather Values

Missing weather data is represented as:

```text
NA
```

instead of a proper null value.

---

# Modeling Notes

Several columns intentionally create realistic machine-learning challenges.

### Cancellation Prediction

Target column:

```text
cancelled
```

Class imbalance exists because cancellations occur in only about 6.5% of orders.

### Delivery-Time Prediction

Target column:

```text
delivery_time_min
```

Key drivers include:

- distance_km
- prep_time_min
- rider_load
- weather
- order hour effects

### Anomaly Detection

Ground truth:

```text
anomaly_truth.csv
```

Contains 120 synthetically injected abnormal orders.

### Recommendation Systems

Data source:

```text
interactions.csv
```

Suitable for collaborative filtering and matrix-factorization methods.

### Ticket Classification

Data source:

```text
tickets.csv
```

A multiclass NLP classification problem with six support categories.

### Retrieval-Augmented Generation (RAG)

Data sources:

```text
help_center.json
golden_set.json
```

The help-center corpus acts as a knowledge base, while the golden set provides retrieval evaluation queries and expected document identifiers.

---

# Reproducibility

To regenerate all files:

```bash
python data/generate_data.py
```

The generator should be committed unchanged, together with every generated CSV and JSON output file.
# Part C reproduction

Run from the repository root:

```powershell
$env:PYTHONPATH="."
python scripts\partC_customer_intelligence.py
```

The script reads `customers.csv`, `interactions.csv`, `anomaly_truth.csv`, `train.csv`, and `test.csv`, then writes `reports/partC_customer_intelligence.md`.


# Part D: Support Assistant

Inputs: `data/tickets.csv` (600 tickets), `data/help_center.json` (18 policies), `data/golden_set.json` (16 queries), `data/oos_questions.json` (8 unsupported queries).

## Reproduction (PowerShell, from repository root)

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH="."
python scripts\partD_build_index.py
$env:PARTD_MODE="local"
python scripts\partD_support_assistant.py
```

Local mode downloads the MiniLM embedding and MS MARCO cross-encoder models on first use; cache them before offline execution. Chroma collection is cosine with indexed strings `doc_id: text` and metadata category. The `chroma_store/` folder is ignored and rebuilt using the index script.

## Deterministic lightweight fallback

```powershell
$env:PARTD_MODE="stub"
python scripts\partD_support_assistant.py
```

This mode requires only numpy, pandas, scikit-learn and tabulate, uses TF-IDF and heuristic classification instead of neural models, and is explicitly identified in the report. It does **not** satisfy the neural-model/cross-encoder/Chroma evaluation requirements. It is provided for smoke testing.

Human scores: fill the eight `human_score` cells in `reports/partD_human_review.csv` and rerun to calculate MAE and agreement.

# Part E: Order Intelligence Serving and MLOps

This is a **merge-ready Part E overlay**. Copy its directories into the existing `Capstone_Project` root, retaining existing Part A–D files. It does **not** contain trained `.joblib` models. Only load joblib artifacts from trusted sources.

## Required local artifacts

- `models/eta_pipeline.joblib`
- `models/cancel_pipeline.joblib`
- `models/cancel_threshold.json` (supplied, threshold 0.56)
- `data/train.csv`, `data/test.csv`, `data/restaurants.csv`, `data/help_center.json`
- `src/features.py`, `src/retrieval.py`, `src/support_assistant.py`, `guardrails/input_guard.py`, `guardrails/output_guard.py`

## Reproduce from the repository root (PowerShell)

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH="."
python -m mlops.pipeline_gates
python -m mlops.pipeline_gates --inject-constant
python -m scripts.partE_serving_and_responsible_ai
python -m tests.api_checks
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The first gate prints `PASS: all release gates` only when all thresholds pass; the deliberate constant-feature run prints `FAIL` and exits nonzero. The report command prints actual ETA RMSE, cancel PR-AUC, shifted-distance PSI and fairness ratio. The API check prints five-row parity and monitoring statistics. Uvicorn starts on port 8000.

Open `http://localhost:8000/docs` for interactive API documentation and `http://localhost:8000/health` for health.

## Endpoints

`GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`.

Prediction request fields: restaurant_id, customer_id, order_ts, city, items, order_value_inr, distance_km, prep_time_min, rider_load, weather, payment_mode, promo_used; optional is_value_outlier (default 0). The live API requires complete nonmissing values and a valid weather category. Its feature transformer joins restaurant attributes and uses frozen training frequency counts.

## Free-path choices

- Saved scikit-learn/XGBoost pipelines; no hosted inference fees.
- Support retrieval defaults to deterministic local TF-IDF (`PARTD_MODE=stub`). Set `PARTD_MODE=local` after downloading the sentence embedding and reranking models. The local retrieval module may download models on first use.
- Docker is optional; if unavailable, document the limitation rather than inventing a health result.
- Chroma is not bundled in this overlay and must be rebuilt by the Part D index script if that path is required.

## Source-data dictionary

See `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and the generated privacy table for each field in all eight source datasets. Model cards and Part E report are regenerated with actual values locally.

## Version control

Make meaningful commits during genuine development; the required 12 commits over eight dates cannot be synthesized or backdated as evidence.
