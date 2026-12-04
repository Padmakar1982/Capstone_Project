"""Shared feature helpers for later project parts."""
def add_time_features(df):
    out = df.copy()
    out["order_hour"] = out["order_ts"].dt.hour
    out["is_peak"] = out["order_hour"].between(19, 21).astype(int)
    return out
