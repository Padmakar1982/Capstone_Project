# Part E: Serving, MLOps, Monitoring and Responsible AI

## Model evaluation
ETA test RMSE **4.9810** versus baseline **14.7496**, improvement **66.23%**. Cancellation PR-AUC **0.3385**, positive rate **0.0656**, threshold **0.5600**.

## Drift: unshifted test versus train
| feature         |   bins |      ks_stat |       ks_p |         psi | status   | model_feature   |
|:----------------|-------:|-------------:|-----------:|------------:|:---------|:----------------|
| items           |      6 |   0.00804766 |   0.99962  | 0.000743792 | no drift | True            |
| order_value_inr |     10 |   0.0132734  |   0.886114 | 0.00167648  | no drift | True            |
| distance_km     |     10 |   0.0141768  |   0.847073 | 0.00308518  | no drift | True            |
| prep_time_min   |     10 |   0.0143605  |   0.832381 | 0.00297127  | no drift | True            |
| rider_load      |      5 |   0.00476866 |   1        | 0.000899002 | no drift | True            |
| promo_used      |      1 |   0.00804766 |   0.99962  | 0           | no drift | True            |
| weather         |      4 | nan          | nan        | 0.000681698 | no drift | categorical     |

## Drift: shifted test versus train
| feature         |   bins |      ks_stat |           ks_p |         psi | status            | model_feature   |
|:----------------|-------:|-------------:|---------------:|------------:|:------------------|:----------------|
| items           |      6 |   0.00804766 |   0.99962      | 0.000743792 | no drift          | True            |
| order_value_inr |     10 |   0.0132734  |   0.886114     | 0.00167648  | no drift          | True            |
| distance_km     |     10 |   0.617845   |   3.40905e-321 | 9.53658     | significant drift | True            |
| prep_time_min   |     10 |   0.0143605  |   0.832381     | 0.00297127  | no drift          | True            |
| rider_load      |      5 |   0.00476866 |   1            | 0.000899002 | no drift          | True            |
| promo_used      |      1 |   0.00804766 |   0.99962      | 0           | no drift          | True            |
| weather         |      4 | nan          | nan            | 0.232559    | significant drift | categorical     |

Retraining rule: Investigate PSI >=0.1 with slice-level diagnostics and source-data checks; prioritise PSI >0.2 for review. Retrain only after data validation, a fresh time-based holdout, fairness checks and release-gate approval.

## Fairness at fixed cancellation threshold
| city      |   n |   positive_count |   selection_rate |      TPR |      FPR |   precision |
|:----------|----:|-----------------:|-----------------:|---------:|---------:|------------:|
| Bengaluru | 518 |               33 |         0.194981 | 0.575758 | 0.169072 |    0.188119 |
| Delhi     | 450 |               25 |         0.171111 | 0.64     | 0.143529 |    0.207792 |
| Hyderabad | 426 |               29 |         0.180751 | 0.62069  | 0.148615 |    0.233766 |
| Mumbai    | 525 |               29 |         0.234286 | 0.689655 | 0.207661 |    0.162602 |
| Pune      | 473 |               41 |         0.183932 | 0.536585 | 0.150463 |    0.252874 |

Demographic parity difference **0.0632**; equal-opportunity difference **0.1531**; selection ratio **0.7304** (flagged below 0.80). Small positive counts per city make TPR unstable; investigate uncertainty and consider targeted calibration, trading off operating cost and equal treatment.

## Privacy classification
| file              | column_or_key       | classification    | handling                                                  |
|:------------------|:--------------------|:------------------|:----------------------------------------------------------|
| orders.csv        | order_id            | direct identifier | Exclude from logs; use only where operationally necessary |
| orders.csv        | customer_id         | direct identifier | Exclude from logs; use only where operationally necessary |
| orders.csv        | restaurant_id       | direct identifier | Exclude from logs; use only where operationally necessary |
| orders.csv        | order_ts            | quasi-identifier  | Avoid raw logging; aggregate or minimise                  |
| orders.csv        | city                | quasi-identifier  | Avoid raw logging; aggregate or minimise                  |
| orders.csv        | items               | non-identifying   | Keep only if needed for modelling or audit                |
| orders.csv        | order_value_inr     | quasi-identifier  | Avoid raw logging; aggregate or minimise                  |
| orders.csv        | distance_km         | quasi-identifier  | Avoid raw logging; aggregate or minimise                  |
| orders.csv        | prep_time_min       | non-identifying   | Keep only if needed for modelling or audit                |
| orders.csv        | rider_load          | non-identifying   | Keep only if needed for modelling or audit                |
| orders.csv        | weather             | non-identifying   | Keep only if needed for modelling or audit                |
| orders.csv        | payment_mode        | quasi-identifier  | Avoid raw logging; aggregate or minimise                  |
| orders.csv        | promo_used          | non-identifying   | Keep only if needed for modelling or audit                |
| orders.csv        | delivery_time_min   | non-identifying   | Keep only if needed for modelling or audit                |
| orders.csv        | cancelled           | non-identifying   | Keep only if needed for modelling or audit                |
| orders.csv        | refund_issued       | non-identifying   | Keep only if needed for modelling or audit                |
| restaurants.csv   | restaurant_id       | direct identifier | Exclude from logs; use only where operationally necessary |
| restaurants.csv   | cuisine             | non-identifying   | Keep only if needed for modelling or audit                |
| restaurants.csv   | rating              | non-identifying   | Keep only if needed for modelling or audit                |
| restaurants.csv   | avg_prep_min        | non-identifying   | Keep only if needed for modelling or audit                |
| restaurants.csv   | price_tier          | non-identifying   | Keep only if needed for modelling or audit                |
| customers.csv     | customer_id         | direct identifier | Exclude from logs; use only where operationally necessary |
| customers.csv     | city                | quasi-identifier  | Avoid raw logging; aggregate or minimise                  |
| customers.csv     | monthly_orders      | quasi-identifier  | Avoid raw logging; aggregate or minimise                  |
| customers.csv     | avg_order_value_inr | quasi-identifier  | Avoid raw logging; aggregate or minimise                  |
| customers.csv     | promo_share         | quasi-identifier  | Avoid raw logging; aggregate or minimise                  |
| customers.csv     | late_night_share    | quasi-identifier  | Avoid raw logging; aggregate or minimise                  |
| anomaly_truth.csv | order_id            | direct identifier | Exclude from logs; use only where operationally necessary |
| interactions.csv  | user_id             | direct identifier | Exclude from logs; use only where operationally necessary |
| interactions.csv  | restaurant_id       | direct identifier | Exclude from logs; use only where operationally necessary |
| interactions.csv  | rating              | non-identifying   | Keep only if needed for modelling or audit                |
| tickets.csv       | ticket_id           | direct identifier | Exclude from logs; use only where operationally necessary |
| tickets.csv       | text                | quasi-identifier  | Avoid raw logging; aggregate or minimise                  |
| tickets.csv       | category            | non-identifying   | Keep only if needed for modelling or audit                |
| help_center.json  | doc_id              | non-identifying   | Keep only if needed for modelling or audit                |
| help_center.json  | text                | quasi-identifier  | Avoid raw logging; aggregate or minimise                  |
| golden_set.json   | question            | quasi-identifier  | Avoid raw logging; aggregate or minimise                  |
| golden_set.json   | expected_doc_id     | non-identifying   | Keep only if needed for modelling or audit                |

Prediction logs should store no order/customer identifiers at all. Pseudonymisation replaces identifiers with reversible or linkable tokens; anonymisation irreversibly prevents reasonable re-identification.

## Human oversight
| band   | risk_probability   | action                         |   expected_orders_per_1000 |   contact_cost_inr_per_1000 |
|:-------|:-------------------|:-------------------------------|---------------------------:|----------------------------:|
| low    | <0.280             | no action                      |                    479.933 |                        0    |
| medium | 0.280 to <0.560    | proactive confirmation message |                    325.669 |                     4885.03 |
| high   | >=0.560            | human support call             |                    194.398 |                     2915.97 |

The three bands use the Part B cost threshold and a midpoint operational subdivision; the midpoint is a proposed oversight rule, not an independently cost-optimised threshold. Contact costs are illustrative based on INR 15 per proactive contact; false negatives incur INR 120 when realised.

## Operational limitations
Latency, API parity, logs, release-gate pass/fail and Docker evidence must be appended to `docs/verification_log.md` after running against local `.joblib` artifacts.
