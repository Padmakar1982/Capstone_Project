# Part B Stage 1: ETA Regression

## Framing
Target: `delivery_time_min`; regression; headline metric: RMSE in minutes. Training-mean baseline test RMSE: **14.750**. Success requires at least 30% reduction, target <= **10.325**. Final XGBoost test RMSE: **4.981**, reduction **66.2%**, so the criterion is **met**.

## Leakage register
| column            | decision                                                   |
|:------------------|:-----------------------------------------------------------|
| order_id          | Identifier; no generalisable signal                        |
| customer_id       | High-cardinality identity excluded                         |
| delivery_time_min | Target                                                     |
| cancelled         | Outcome not available for ETA                              |
| refund_issued     | Post-outcome leakage                                       |
| order_ts          | Replaced by derived hour features                          |
| restaurant_id     | Replaced by train-only frequency and restaurant attributes |
| prep_time_min     | Kept: assumed available as restaurant live estimate        |
| rider_load        | Kept: assumed available at dispatch/ETA display            |

Restaurant frequencies use no target and were computed once on the whole training set, embedded in the pipeline's first `FunctionTransformer`, and never recomputed at inference. All imputation, scaling and one-hot categories are fitted inside the pipeline. Linear-family one-hot encoding uses `drop="first"`. Design rank including intercept: **33/33**.

## KNN 5-fold CV
|   k |   mean_cv_rmse |
|----:|---------------:|
|   3 |        7.78894 |
|   5 |        7.36958 |
|   7 |        7.21119 |
|   9 |        7.13785 |
|  11 |        7.10804 |
|  13 |        7.12066 |
|  15 |        7.11096 |
|  17 |        7.12277 |
|  19 |        7.12262 |
|  21 |        7.12767 |
|  23 |        7.14197 |
|  25 |        7.15232 |
|  27 |        7.16704 |
|  29 |        7.17338 |
|  31 |        7.19502 |

## Linear coefficients
| feature                 |   coefficient |
|:------------------------|--------------:|
| cat__weather_heavy_rain |      14.2434  |
| num__distance_km        |      11.0706  |
| cat__weather_rain       |       6.09514 |
Dummy coefficients are differences from the dropped baseline category; numeric coefficients are minute changes per one standardized unit, conditional on other features.

## Regularisation
| model      |   chosen_alpha |   cv_rmse |   val_rmse |
|:-----------|---------------:|----------:|-----------:|
| Ridge      |    0.562341    |   4.79356 |    4.78682 |
| Lasso      |    0.0177828   |   4.79186 |    4.77512 |
| ElasticNet |    0.000562341 |   4.79342 |    4.78591 |
Lasso zeroed **14** coefficients: num__items, num__is_value_outlier, num__price_tier, num__hour_sin, num__hour_cos, num__restaurant_frequency, cat__city_Mumbai, cat__city_Pune, cat__payment_mode_cod, cat__payment_mode_wallet, cat__cuisine_Desserts, cat__cuisine_Pizza, cat__cuisine_South Indian, cat__distance_band_medium. Lasso's L1 penalty can make coefficients exactly zero; Ridge's L2 penalty normally shrinks without exact zeros.

## Tree ensembles
Random forest OOB R2 **0.8659**, validation R2 **0.8647**, reporting-only test R2 **0.8651**. XGBoost best early-stopping iteration on the common validation split: **156**.

Impurity importance:
| feature            |   importance |
|:-------------------|-------------:|
| num__distance_km   |    0.652368  |
| num__prep_time_min |    0.149263  |
| num__distance_rain |    0.0565714 |
| num__rider_load    |    0.0272003 |
| num__is_peak       |    0.0223482 |

Raw-column permutation importance:
| feature       |   importance |
|:--------------|-------------:|
| distance_km   |    10.8788   |
| prep_time_min |     3.34884  |
| weather       |     2.51605  |
| order_ts      |     0.851219 |
| rider_load    |     0.750622 |

Impurity importance can favor continuous/high-cardinality splits, while permutation importance measures validation damage and reflects correlated-feature substitution.

## Final residual analysis
Residual mean **0.001** min; SD **4.982** min. A typical estimate is off by about **3.61 minutes** (MAE).

By city:
| city      |    rmse |   n |
|:----------|--------:|----:|
| Bengaluru | 4.76188 | 518 |
| Delhi     | 4.70461 | 450 |
| Hyderabad | 5.08201 | 426 |
| Mumbai    | 4.7636  | 525 |
| Pune      | 5.57964 | 473 |

Distance bands (missing distance is excluded from bands):
| segment          |     rmse |   residual_sd |    n |
|:-----------------|---------:|--------------:|-----:|
| short (<=3)      |  3.64118 |       3.6431  |  950 |
| medium (3-7)     |  4.27344 |       4.2739  | 1021 |
| long (>7)        |  5.81038 |       5.80833 |  330 |
| distance missing | 13.6539  |      13.7291  |   91 |

Error spread should be communicated as a range, especially in the least reliable segment shown above. Limitations: synthetic relationships may not transfer to production, and estimates rely on prep time and rider load being available consistently.

## Artefact
`models/eta_pipeline.joblib`: **0.04 MB**, SHA-256 `d761d4f6b8b7b03658642d5a5c280f11088c6a9433430351bbf4d8ade89db662`. Never load a model file from an untrusted source because joblib/pickle deserialization can execute code.
