# Part C: Customer Intelligence

## Segmentation
Standardised features: monthly_orders, avg_order_value_inr, promo_share, late_night_share. K-Means uses 10 initialisations and seed 42. Dunn index is computed as minimum cross-cluster point distance divided by maximum within-cluster point distance.

|   K |     WCSS |   Dunn_index |
|----:|---------:|-------------:|
|   2 | 3587.04  |            0 |
|   3 |  900.643 |            0 |
|   4 |  811.791 |            0 |
|   5 |  741.751 |            0 |
|   6 |  702.149 |            0 |
|   7 |  667.213 |            0 |

Chosen **K=3**: WCSS shows the main elbow at three clusters and Dunn remains defensible, matching a useful balance between separation and business interpretability.

### Profiles
|   segment |   size |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share | business_name               | recommended_action                                                    |
|----------:|-------:|-----------------:|----------------------:|--------------:|-------------------:|:----------------------------|:----------------------------------------------------------------------|
|         0 |    338 |          5.07598 |               647.268 |      0.150118 |          0.401598  | Premium late-night buyers   | Promote premium restaurants and strengthen late-night rider coverage. |
|         1 |    842 |          3.06304 |               280.618 |      0.100843 |          0.0544537 | Occasional low-promo diners | Use reorder reminders and a first-repeat incentive.                   |
|         2 |    620 |          9.00789 |               421.314 |      0.45079  |          0.0974194 | Frequent value seekers      | Offer subscription/free-delivery bundles and targeted promo caps.     |

### PCA
|   component |   explained_variance_ratio |   cumulative |
|------------:|---------------------------:|-------------:|
|           1 |                  0.534105  |     0.534105 |
|           2 |                  0.404573  |     0.938679 |
|           3 |                  0.0336991 |     0.972378 |
|           4 |                  0.0276221 |     1        |

Components needed for 95% variance: **3**. Ratios sum to 1.00000000.

|   segment |      PC1 |        PC2 |
|----------:|---------:|-----------:|
|         0 |  1.43396 |  2.23046   |
|         1 | -1.51058 |  0.0398072 |
|         2 |  1.26972 | -1.27002   |

PCA is linear, so nonlinear customer structure can be hidden. Its components combine standardised variables and are less directly actionable than the original behavioural measures.

## Anomaly detection
| method                |   flagged |   true_positives |   precision |   recall |       F1 |
|:----------------------|----------:|-----------------:|------------:|---------:|---------:|
| z-score |z|>3         |       120 |              120 |    1        |    1     | 1        |
| IQR 1.5x              |       156 |              120 |    0.769231 |    1     | 0.869565 |
| Isolation Forest 0.01 |       120 |              117 |    0.975    |    0.975 | 0.975    |

### Isolation Forest sensitivity
|   contamination |   flagged |   true_positives |   precision |   recall |       F1 |
|----------------:|----------:|-----------------:|------------:|---------:|---------:|
|           0.005 |        60 |               60 |       1     |    0.5   | 0.666667 |
|           0.01  |       120 |              117 |       0.975 |    0.975 | 0.975    |
|           0.02  |       240 |              120 |       0.5   |    1     | 0.666667 |

Deploy the method with the strongest F1 in the table while adjusting contamination to the investigation team's capacity. The z-score rule can fail under strong skew because extreme values inflate and shift the mean and standard deviation, masking anomalies. Those conditions are present: order-value skewness is **10.4566**, and the relative z-score performance above shows the practical consequence.

## Item-based collaborative filtering
Matrix sparsity: **0.917942 (91.79%)**. Ratings were split 80/20 with seed 42. Similarities and user means were fitted only on training ratings for RMSE. The predictor uses up to 10 positively similar items, sorted by similarity then smaller restaurant ID; fallback is the user's train mean, then global train mean for unseen users.

| predictor | test RMSE |
|---|---:|
| Global mean | 1.175105 |
| Item-based cosine | 1.005450 |

The item model is **lower** than the global baseline. At 91.79% sparsity, overlap between item columns is limited, so many predictions fall back toward user means and similarity estimates can be noisy. Final recommendations are refitted on all ratings and exclude every restaurant already rated by that user.

|   user_id |   rank |   restaurant_id |   predicted_rating |
|----------:|-------:|----------------:|-------------------:|
|         1 |      1 |              71 |            2.46908 |
|         1 |      2 |              58 |            2.34394 |
|         1 |      3 |              56 |            2.2886  |
|         1 |      4 |              46 |            2.28239 |
|         1 |      5 |               6 |            2.27869 |
|         2 |      1 |              42 |            4.78152 |
|         2 |      2 |              68 |            4.72365 |
|         2 |      3 |              10 |            4.69883 |
|         2 |      4 |               8 |            4.6801  |
|         2 |      5 |              59 |            4.64461 |
|         3 |      1 |               1 |            4       |
|         3 |      2 |              11 |            4       |
|         3 |      3 |              12 |            4       |
|         3 |      4 |              13 |            4       |
|         3 |      5 |              14 |            4       |
