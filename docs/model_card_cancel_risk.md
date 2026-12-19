# Cancellation Risk Model Card

Intended use: proactive order confirmation, not automatic rejection of orders.

Training data: same Part A train/test split; threshold chosen in Part B using training-only out-of-fold business cost.

Test PR-AUC: **0.3385**; positive rate **0.0656**; threshold **0.5600**; precision **0.2043**, recall **0.6051**.

By city:
| city      |   n |   precision |      TPR |      FPR |
|:----------|----:|------------:|---------:|---------:|
| Bengaluru | 518 |    0.188119 | 0.575758 | 0.169072 |
| Delhi     | 450 |    0.207792 | 0.64     | 0.143529 |
| Hyderabad | 426 |    0.233766 | 0.62069  | 0.148615 |
| Mumbai    | 525 |    0.162602 | 0.689655 | 0.207661 |
| Pune      | 473 |    0.252874 | 0.536585 | 0.150463 |

Limitations: rare positives, uncertain subgroup rates, and changes in payment/weather mix.

Ethical considerations: do not deny service solely because of a flag; route high-risk orders to human support.
