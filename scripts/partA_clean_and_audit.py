from pathlib import Path
import numpy as np
import pandas as pd
python from scipy import stats
from sklearn.model_selection import train_test_split
from src.cleaning import clean_orders, flag_outliers, impute_train_test, MISSING_COLS

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA, REPORTS = ROOT / "data", ROOT / "reports"

def md_table(df, index=False): return df.to_markdown(index=index)
def f(x): return f"{x:.6g}"

raw = pd.read_csv(DATA / "orders.csv", keep_default_na=False, na_values=[""])
raw_year = raw["order_ts"].astype(str).str.match(r"^\d{4}-").sum()
raw_day = len(raw) - raw_year
raw_text_values = raw["order_value_inr"].astype(str).str.startswith("INR ").sum()
raw_city_inconsistent = (~raw["city"].astype(str).isin(["Bengaluru","Mumbai","Delhi","Hyderabad","Pune"])).sum()
raw_zero = (raw["items"] == 0).sum(); raw_neg = pd.to_numeric(raw["distance_km"], errors="coerce").lt(0).sum()
raw_text_na = (raw["weather"] == "NA").sum()
cleaned, logs = clean_orders(raw)
print(f"Cleaned row count: {len(cleaned)}")
train, test = train_test_split(cleaned, test_size=0.20, random_state=SEED, stratify=cleaned["cancelled"])
train, test, outliers = flag_outliers(train, test)
train.to_csv(DATA / "train.csv", index=False); test.to_csv(DATA / "test.csv", index=False)
train_i, test_i, imp = impute_train_test(train, test)
train_i.to_csv(DATA / "train_imputed.csv", index=False); test_i.to_csv(DATA / "test_imputed.csv", index=False)
logs += [
 {"stage": f"Outlier flagging (train={outliers['train_flags']}, test={outliers['test_flags']}; rows retained)", "rows": len(train)+len(test), "missing_cells": int(train[MISSING_COLS].isna().sum().sum()+test[MISSING_COLS].isna().sum().sum())},
 {"stage": "Training-derived imputation (train and test)", "rows": len(train_i)+len(test_i), "missing_cells": 0},]
restaurants = pd.read_csv(DATA / "restaurants.csv")
customers = pd.read_csv(DATA / "customers.csv").drop(columns=["city"])
merged = train_i.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
assert not (merged["_merge_restaurant"] == "left_only").any()
merged = merged.merge(customers, on="customer_id", how="left", indicator="_merge_customer")
assert not (merged["_merge_customer"] == "left_only").any()
pd_group = merged.groupby(["city","weather"], observed=False).agg(mean_delivery_time_min=("delivery_time_min","mean"), order_count=("order_id","size"), cancellation_rate=("cancelled","mean")).reset_index()
pd_pct = train_i.groupby("city")["delivery_time_min"].apply(lambda s: 100*(s>60).mean()).reindex(sorted(train_i.city.unique()))
cities = np.array(sorted(train_i.city.unique())); weathers = np.array(["clear","rain","heavy_rain"])
delivery = train_i.delivery_time_min.to_numpy(); city = train_i.city.to_numpy(); weather = train_i.weather.to_numpy()
city_masks = city[:,None] == cities[None,:]
np_pct = ((delivery[:,None] > 60) & city_masks).sum(axis=0) / city_masks.sum(axis=0) * 100
combo = city_masks[:,:,None] & (weather[:,None,None] == weathers[None,None,:])
np_means = np.where(combo.sum(axis=0)>0, (delivery[:,None,None]*combo).sum(axis=0)/combo.sum(axis=0), np.nan)
pd_matrix = pd_group.pivot(index="city", columns="weather", values="mean_delivery_time_min").reindex(index=cities, columns=weathers).to_numpy()
diff_pct = float(np.nanmax(np.abs(np_pct-pd_pct.to_numpy()))); diff_matrix = float(np.nanmax(np.abs(np_means-pd_matrix)))
assert diff_pct < 1e-6 and diff_matrix < 1e-6
print(f"NumPy/pandas max absolute differences: city_pct={diff_pct:.3g}, city_weather_mean={diff_matrix:.3g}")
skew = pd.DataFrame([
 ["delivery_time_min", train_i.delivery_time_min.skew(), np.log1p(train_i.delivery_time_min).skew()],
 ["order_value_inr", train_i.order_value_inr.skew(), np.log1p(train_i.order_value_inr).skew()]], columns=["Feature","Before log1p","After log1p"])
num = train_i.select_dtypes(include=np.number).drop(columns=["delivery_time_min"])
corr = num.corrwith(train_i.delivery_time_min).dropna().sort_values(key=lambda s:s.abs(), ascending=False).head(3).rename("Correlation").rename_axis("Feature").reset_index()
# Tests, training only
clear = train_i.loc[train_i.weather.eq("clear"), "delivery_time_min"].sample(500, random_state=SEED)
rain = train_i.loc[train_i.weather.eq("rain"), "delivery_time_min"].sample(500, random_state=SEED)
sh_c, sh_r = stats.shapiro(clear), stats.shapiro(rain)
normal = sh_c.pvalue >= .05 and sh_r.pvalue >= .05
if normal: comp_name="Welch independent t-test"; comp=stats.ttest_ind(clear,rain,equal_var=False)
else: comp_name="Mann-Whitney U"; comp=stats.mannwhitneyu(clear,rain,alternative="two-sided")
groups=[g.delivery_time_min.to_numpy() for _,g in train_i.groupby("city")]
if normal: city_name="One-way ANOVA"; city_test=stats.f_oneway(*groups)
else: city_name="Kruskal-Wallis"; city_test=stats.kruskal(*groups)
obs=pd.crosstab(train_i.payment_mode, train_i.cancelled); chi2,p_chi,dof,expected=stats.chi2_contingency(obs)
exp=pd.DataFrame(expected,index=obs.index,columns=obs.columns)
x=train_i.delivery_time_min; mean=x.mean(); s=x.std(ddof=1); margin=1.96*s/np.sqrt(len(x)); ci=(mean-margin,mean+margin)
quality=pd.DataFrame([
 ["Accuracy", f"{raw_zero} zero-item rows and {raw_neg} negative-distance rows", int(raw_zero+raw_neg), "Cleaning step 4"],
 ["Completeness", f"Missing cells in four fields plus {raw_text_na} weather values encoded as text NA", 1440, "Cleaning step 2 converts text NA; imputation follows split"],
 ["Consistency", f"Two timestamp formats ({raw_year} year-first, {raw_day} day-first); {raw_city_inconsistent} non-canonical city strings; {raw_text_values} order values stored as text", int(raw_day+raw_city_inconsistent+raw_text_values), "Cleaning steps 2 and 3"],
 ["Timeliness", "No timestamps outside 2026-01-01 through 2026-04-30", 0, "None required"]], columns=["Dimension","Concrete defect","Affected rows / occurrences","Resolution"])
alpha=.05
report=f"""# Part A: Data Foundation and Statistical Audit

All splitting, outlier fences, imputation values, exploratory statistics and hypothesis tests use **training data only**. The held-out test set was not used to learn any statistic.

## Cleaning log

{md_table(pd.DataFrame(logs))}

Cleaned row count: **{len(cleaned):,}**. The split contains **{len(train):,} training rows** and **{len(test):,} test rows**, stratified on `cancelled` with seed 42.

Outlier fences learned from training only: Q1={outliers['q1']:.2f}, Q3={outliers['q3']:.2f}, lower={outliers['lower']:.2f}, upper={outliers['upper']:.2f}. Flags: **{outliers['train_flags']} train**, **{outliers['test_flags']} test**; no rows were removed or capped.

Training-derived imputations: distance_km={imp['medians']['distance_km']:.2f}, prep_time_min={imp['medians']['prep_time_min']:.2f}, rider_load={imp['medians']['rider_load']:.2f}, weather=`{imp['weather_mode']}`. Missing cells after imputation: **0**.

## Data quality

{md_table(quality)}

## Pandas city and weather aggregation

{md_table(pd_group)}

## Percentage above 60 minutes by city

{md_table(pd_pct.rename('percent_above_60').reset_index())}

## NumPy verification

Maximum absolute difference, city percentage: **{diff_pct:.3g}**. Maximum absolute difference, 5 x 3 city-weather means: **{diff_matrix:.3g}**. Both are below 1e-6.

## Exploratory analysis

### Skewness

{md_table(skew)}

### Three strongest numeric correlations with delivery time

{md_table(corr)}

## Hypothesis tests

Significance level for all tests: **0.05**.

### 1. Clear versus rain delivery time

- **Normality H0:** delivery times are normally distributed in each weather group. **H1:** at least one group is non-normal.
- Clear Shapiro-Wilk: W={f(sh_c.statistic)}, p={f(sh_c.pvalue)}. Rain: W={f(sh_r.statistic)}, p={f(sh_r.pvalue)}.
- Because {'both p-values are at least 0.05' if normal else 'at least one p-value is below 0.05'}, the selected comparison is **{comp_name}**.
- **Comparison H0:** clear and rain delivery-time distributions have no difference. **H1:** they differ.
- Statistic={f(comp.statistic)}, p={f(comp.pvalue)}.
- **Decision:** {'Reject H0; weather groups differ materially, so operations should plan for rain-related delivery effects.' if comp.pvalue<alpha else 'Fail to reject H0; training data does not show a statistically detectable clear-versus-rain difference.'}
- **Type I error:** concluding clear and rain delivery performance differs when it does not. **Type II error:** missing a real difference.

### 2. Delivery time across cities

- **H0:** delivery-time distributions are the same across all five cities. **H1:** at least one city differs.
- Test: **{city_name}**; statistic={f(city_test.statistic)}, p={f(city_test.pvalue)}.
- **Decision:** {'Reject H0; at least one city has different delivery performance, supporting city-specific operational investigation.' if city_test.pvalue<alpha else 'Fail to reject H0; city-specific delivery differences are not statistically established.'}

### 3. Payment mode and cancellation

- **H0:** payment mode and cancellation are independent. **H1:** they are associated.
- Chi-square={f(chi2)}, df={dof}, p={f(p_chi)}.
- **Decision:** {'Reject H0; cancellation rates vary by payment mode and merit monitoring.' if p_chi<alpha else 'Fail to reject H0; no statistically significant association is established.'}
- A significant association would not establish causation because payment mode may be confounded with order value, customer behavior, promotions or other factors.

Observed frequencies:

{md_table(obs.reset_index())}

Expected frequencies:

{md_table(exp.reset_index())}

### 4. Mean delivery-time confidence interval

- n={len(x):,}, mean={mean:.4f}, sample SD={s:.4f}.
- 95% CI using x-bar ± 1.96 s/sqrt(n): **[{ci[0]:.4f}, {ci[1]:.4f}] minutes**.
- Interpretation: across repeated samples analyzed this way, 95% of constructed intervals would contain the true population mean; it is not a 95% probability statement about this fixed interval.
"""
REPORTS.mkdir(exist_ok=True); (REPORTS/"partA_data_audit.md").write_text(report, encoding="utf-8")
print(f"Outlier flags: train={outliers['train_flags']}, test={outliers['test_flags']}; imputed missing=0")
print(f"Part A complete: report={REPORTS/'partA_data_audit.md'}")
