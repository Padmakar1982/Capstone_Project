# Part A: Data Foundation and Statistical Audit

All splitting, outlier fences, imputation values, exploratory statistics and hypothesis tests use **training data only**. The held-out test set was not used to learn any statistic.

## Cleaning log

| stage                                                |   rows |   missing_cells |
|:-----------------------------------------------------|-------:|----------------:|
| Raw                                                  |  12400 |            1245 |
| Cleaning step 1: remove exact duplicates             |  12000 |            1200 |
| Cleaning step 2: standardise strings                 |  12000 |            1440 |
| Cleaning step 3: correct types                       |  12000 |            1440 |
| Cleaning step 4: remove impossible values            |  11960 |            1437 |
| Outlier flagging (train=124, test=30; rows retained) |  11960 |            1437 |
| Training-derived imputation (train and test)         |  11960 |               0 |

Cleaned row count: **11,960**. The split contains **9,568 training rows** and **2,392 test rows**, stratified on `cancelled` with seed 42.

Outlier fences learned from training only: Q1=404.00, Q3=1066.00, lower=-589.00, upper=2059.00. Flags: **124 train**, **30 test**; no rows were removed or capped.

Training-derived imputations: distance_km=3.56, prep_time_min=18.20, rider_load=2.00, weather=`clear`. Missing cells after imputation: **0**.

## Data quality

| Dimension    | Concrete defect                                                                                                            |   Affected rows / occurrences | Resolution                                                 |
|:-------------|:---------------------------------------------------------------------------------------------------------------------------|------------------------------:|:-----------------------------------------------------------|
| Accuracy     | 25 zero-item rows and 15 negative-distance rows                                                                            |                            40 | Cleaning step 4                                            |
| Completeness | Missing cells in four fields plus 246 weather values encoded as text NA                                                    |                          1440 | Cleaning step 2 converts text NA; imputation follows split |
| Consistency  | Two timestamp formats (9916 year-first, 2484 day-first); 1481 non-canonical city strings; 1254 order values stored as text |                          5219 | Cleaning steps 2 and 3                                     |
| Timeliness   | No timestamps outside 2026-01-01 through 2026-04-30                                                                        |                             0 | None required                                              |

## Pandas city and weather aggregation

| city      | weather    |   mean_delivery_time_min |   order_count |   cancellation_rate |
|:----------|:-----------|-------------------------:|--------------:|--------------------:|
| Bengaluru | clear      |                  51.683  |          1332 |           0.0593093 |
| Bengaluru | heavy_rain |                  65.6164 |           140 |           0.164286  |
| Bengaluru | rain       |                  57.9879 |           420 |           0.052381  |
| Delhi     | clear      |                  51.3877 |          1304 |           0.0521472 |
| Delhi     | heavy_rain |                  64.7141 |           149 |           0.134228  |
| Delhi     | rain       |                  57.2132 |           409 |           0.0464548 |
| Hyderabad | clear      |                  51.418  |          1249 |           0.0568455 |
| Hyderabad | heavy_rain |                  65.8387 |           119 |           0.117647  |
| Hyderabad | rain       |                  56.6504 |           365 |           0.0630137 |
| Mumbai    | clear      |                  51.4955 |          1502 |           0.0732357 |
| Mumbai    | heavy_rain |                  64.6113 |           186 |           0.134409  |
| Mumbai    | rain       |                  58.1499 |           431 |           0.0742459 |
| Pune      | clear      |                  51.6214 |          1372 |           0.0510204 |
| Pune      | heavy_rain |                  67.6938 |           162 |           0.160494  |
| Pune      | rain       |                  57.2152 |           428 |           0.0560748 |

## Percentage above 60 minutes by city

| city      |   percent_above_60 |
|:----------|-------------------:|
| Bengaluru |            30.2854 |
| Delhi     |            30.7197 |
| Hyderabad |            29.1979 |
| Mumbai    |            30.1085 |
| Pune      |            30.0204 |

## NumPy verification

Maximum absolute difference, city percentage: **0**. Maximum absolute difference, 5 x 3 city-weather means: **1.07e-13**. Both are below 1e-6.

## Exploratory analysis

### Skewness

| Feature           |   Before log1p |   After log1p |
|:------------------|---------------:|--------------:|
| delivery_time_min |        0.71726 |    -0.0730065 |
| order_value_inr   |       10.5778  |     0.674052  |

### Three strongest numeric correlations with delivery time

| Feature       |   Correlation |
|:--------------|--------------:|
| distance_km   |      0.782005 |
| prep_time_min |      0.370282 |
| rider_load    |      0.19145  |

## Hypothesis tests

Significance level for all tests: **0.05**.

### 1. Clear versus rain delivery time

- **Normality H0:** delivery times are normally distributed in each weather group. **H1:** at least one group is non-normal.
- Clear Shapiro-Wilk: W=0.965823, p=2.17467e-09. Rain: W=0.982344, p=9.23174e-06.
- Because at least one p-value is below 0.05, the selected comparison is **Mann-Whitney U**.
- **Comparison H0:** clear and rain delivery-time distributions have no difference. **H1:** they differ.
- Statistic=89128.5, p=3.99596e-15.
- **Decision:** Reject H0; weather groups differ materially, so operations should plan for rain-related delivery effects.
- **Type I error:** concluding clear and rain delivery performance differs when it does not. **Type II error:** missing a real difference.

### 2. Delivery time across cities

- **H0:** delivery-time distributions are the same across all five cities. **H1:** at least one city differs.
- Test: **Kruskal-Wallis**; statistic=2.99359, p=0.558898.
- **Decision:** Fail to reject H0; city-specific delivery differences are not statistically established.

### 3. Payment mode and cancellation

- **H0:** payment mode and cancellation are independent. **H1:** they are associated.
- Chi-square=182.225, df=3, p=2.91723e-39.
- **Decision:** Reject H0; cancellation rates vary by payment mode and merit monitoring.
- A significant association would not establish causation because payment mode may be confounded with order value, customer behavior, promotions or other factors.

Observed frequencies:

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

Expected frequencies:

| payment_mode   |        0 |        1 |
|:---------------|---------:|---------:|
| card           | 1810.27  | 126.731  |
| cod            | 1701.86  | 119.142  |
| upi            | 4577.54  | 320.459  |
| wallet         |  852.331 |  59.6689 |

### 4. Mean delivery-time confidence interval

- n=9,568, mean=53.9166, sample SD=14.5575.
- 95% CI using x-bar ± 1.96 s/sqrt(n): **[53.6249, 54.2083] minutes**.
- Interpretation: across repeated samples analyzed this way, 95% of constructed intervals would contain the true population mean; it is not a 95% probability statement about this fixed interval.
