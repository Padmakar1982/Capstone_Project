# Part B Stage 2: Cancellation Risk

Positive class is `cancelled=1`. Train counts: {0: 8942, 1: 626}; test counts: {0: 2235, 1: 157}. Never-cancel accuracy **0.9344**; no-skill PR-AUC **0.0654**. Accuracy hides false negatives under imbalance; ROC-AUC can look strong because negatives dominate. PR-AUC focuses on positive retrieval quality.

## Leakage evidence
A plain logistic model using post-outcome `refund_issued` and `delivery_time_min` achieved test ROC-AUC **0.9975**. Both are unavailable at order time and excluded thereafter. `prep_time_min` and `rider_load` are retained under the same live-estimate/dispatch availability assumption used for ETA.

## Logistic at 0.5
Confusion matrix `[[2228, 7], [144, 13]]`; precision 0.6500, recall 0.0828, F1 0.1469. Hand calculations equal library metrics (assertion passed).
|   order_id |   probability |   prediction_at_0.5 |
|-----------:|--------------:|--------------------:|
|     100376 |    0.0192055  |                   0 |
|     105045 |    0.201767   |                   0 |
|     105272 |    0.0113927  |                   0 |
|     104708 |    0.00730125 |                   0 |
|     101619 |    0.528894   |                   1 |

Balanced logistic: confusion matrix `[[1656, 579], [41, 116]]`, precision 0.1669, recall 0.7389, F1 0.2723.

## Stratified 5-fold comparison
| approach          |   precision |    recall |        f1 |   pr_auc |   roc_auc |   pr_auc_std |
|:------------------|------------:|----------:|----------:|---------:|----------:|-------------:|
| xgboost_weighted  |    0.171018 | 0.640584  | 0.269783  | 0.267375 |  0.777246 |    0.028472  |
| logistic_default  |    0.505207 | 0.0494857 | 0.0896022 | 0.261539 |  0.777758 |    0.0358362 |
| rf_balanced       |    0.201467 | 0.523898  | 0.290784  | 0.249794 |  0.771601 |    0.0273688 |
| logistic_SMOTE    |    0.154902 | 0.685422  | 0.252611  | 0.248888 |  0.774545 |    0.0303573 |
| logistic_balanced |    0.152226 | 0.678959  | 0.248598  | 0.248692 |  0.776497 |    0.0310811 |
Chosen by mean PR-AUC: **xgboost_weighted**. Near tie within one top-model fold SD: **True**. SMOTE is inside an `imblearn.pipeline.Pipeline`, so only fold-training rows are oversampled.

## Tree pruning
Full tree PR-AUC train/test: **1.0000/0.0765**. Pruned tree: **0.2136/0.2102**; gap changed from 0.9235 to 0.0034. Root Gini hand/library: 0.122291609574/0.122291609574 (assertion passed).

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.27
|   |   |   |--- cat__cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0

```

## Business-cost threshold
OOF-train-selected threshold **0.56**. Test chosen-threshold cost **INR 5430.60/1,000**, precision 0.2043, recall 0.6051, matrix `[[1865, 370], [62, 95]]`. At 0.5: cost **INR 5606.19/1,000**, precision 0.1791, recall 0.6752, matrix `[[1749, 486], [51, 106]]`.

## SHAP
Global top five:
| feature               |   mean_abs_shap |
|:----------------------|----------------:|
| num__rider_load       |        0.468409 |
| num__order_value_inr  |        0.428901 |
| num__distance_km      |        0.426423 |
| cat__payment_mode_cod |        0.408413 |
| num__promo_used       |        0.231253 |

Local explanations (SHAP sum equals raw log-odds margin within 1e-4 for all rows):
| risk case    |   order_id |   probability |   base_value | top contributions                                                                        |   raw_margin |
|:-------------|-----------:|--------------:|-------------:|:-----------------------------------------------------------------------------------------|-------------:|
| highest risk |     107570 |     0.951258  |    0.0565227 | num__distance_km=+0.8543; cat__weather_heavy_rain=+0.7812; cat__payment_mode_cod=+0.5332 |     2.97124  |
| median risk  |     106259 |     0.292167  |    0.0565227 | num__distance_km=-0.4779; num__order_value_inr=-0.4719; num__avg_prep_min=+0.3529        |    -0.884882 |
| lowest risk  |     104266 |     0.0140915 |    0.0565227 | num__rider_load=-1.1396; num__avg_prep_min=-0.8162; num__promo_used=-0.6994              |    -4.24799  |
Positive contributions raise operational risk; negative contributions reduce it.

## Artefact
`cancel_pipeline.joblib` size 0.06 MB, SHA-256 `b9b1c512d21cde94ad3856c8e0cc87b4d974b88f789c153a8813e3bee61e76fc`. Threshold is in `models/cancel_threshold.json`. Never load joblib files from untrusted sources.
