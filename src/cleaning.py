"""Cleaning utilities for Part A. All learned statistics come from training data only."""
from __future__ import annotations
import numpy as np
import pandas as pd

MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
VALID_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}

def _log(df: pd.DataFrame, stage: str) -> dict:
    return {"stage": stage, "rows": len(df), "missing_cells": int(df[MISSING_COLS].isna().sum().sum())}

def clean_orders(df: pd.DataFrame):
    logs = [_log(df, "Raw")]
    out = df.drop_duplicates(keep="first").copy()
    logs.append(_log(out, "Cleaning step 1: remove exact duplicates"))
    out["city"] = out["city"].astype("string").str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    out["weather"] = out["weather"].replace("NA", np.nan)
    logs.append(_log(out, "Cleaning step 2: standardise strings"))
    out["order_value_inr"] = pd.to_numeric(out["order_value_inr"].astype(str).str.replace("INR", "", regex=False).str.replace(",", "", regex=False).str.strip(), errors="raise")
    s = out["order_ts"].astype(str)
    year_first = s.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
    parsed = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    parsed.loc[year_first] = pd.to_datetime(s.loc[year_first], format="%Y-%m-%d %H:%M", errors="raise")
    parsed.loc[~year_first] = pd.to_datetime(s.loc[~year_first], format="%d/%m/%Y %H:%M", errors="raise")
    out["order_ts"] = parsed
    logs.append(_log(out, "Cleaning step 3: correct types"))
    out = out.loc[(out["items"] >= 1) & (out["distance_km"].isna() | (out["distance_km"] > 0))].copy()
    logs.append(_log(out, "Cleaning step 4: remove impossible values"))
    validate_orders(out)
    return out, logs

def validate_orders(df: pd.DataFrame):
    assert not df.duplicated().any(), "Exact duplicates remain"
    assert set(df["city"].dropna().unique()) == VALID_CITIES, "Unexpected city values"
    assert (df["items"] >= 1).all(), "items must be at least 1"
    assert (df.loc[df["distance_km"].notna(), "distance_km"] > 0).all(), "distance must be positive where present"
    assert df["order_ts"].notna().all(), "Unparsed order_ts values"
    assert df["order_ts"].between(pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")).all(), "Timestamp outside required window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric"

def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    train, test = train.copy(), test.copy()
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    for frame in (train, test):
        frame["is_value_outlier"] = ((frame["order_value_inr"] < lower) | (frame["order_value_inr"] > upper)).astype(int)
    return train, test, {"q1": float(q1), "q3": float(q3), "lower": float(lower), "upper": float(upper), "train_flags": int(train.is_value_outlier.sum()), "test_flags": int(test.is_value_outlier.sum())}

def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    train_i, test_i = train.copy(), test.copy()
    numeric = ["distance_km", "prep_time_min", "rider_load"]
    medians = train_i[numeric].median()
    weather_mode = train_i["weather"].mode(dropna=True).iloc[0]
    for frame in (train_i, test_i):
        frame[numeric] = frame[numeric].fillna(medians)
        frame["weather"] = frame["weather"].fillna(weather_mode)
    assert int(train_i[MISSING_COLS].isna().sum().sum()) == 0
    assert int(test_i[MISSING_COLS].isna().sum().sum()) == 0
    return train_i, test_i, {"medians": medians.to_dict(), "weather_mode": weather_mode}
