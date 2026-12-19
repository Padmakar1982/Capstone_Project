# ETA Model Card

Intended use: estimate delivery time at order/dispatch time; not a guaranteed arrival promise.

Training data: Part A stratified 80/20 split, 9,568 training rows; restaurant metadata joined inside the pipeline.

Overall held-out RMSE: **4.9810 minutes**; baseline RMSE **14.7496 minutes**; improvement **66.23%**.

By city:
| city      |   n |    RMSE |
|:----------|----:|--------:|
| Bengaluru | 518 | 4.76188 |
| Delhi     | 450 | 4.70461 |
| Hyderabad | 426 | 5.08201 |
| Mumbai    | 525 | 4.7636  |
| Pune      | 473 | 5.57964 |

Limitations: synthetic training distribution, missing or stale live preparation/load estimates, weather shifts, and longer-distance uncertainty.

Ethical considerations: present ranges where appropriate; monitor geography and avoid overstating precision.
