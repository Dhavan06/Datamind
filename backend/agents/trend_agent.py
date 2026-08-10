"""
Trend agent
Time-series aggregation: resample a value column over a datetime column,
compute period-over-period change, and flag the biggest jump.
"""
import pandas as pd
import numpy as np


def analyze(df: pd.DataFrame, date_col: str, value_col: str, freq: str = "ME") -> dict:
    sub = df[[date_col, value_col]].dropna().copy()
    sub[date_col] = pd.to_datetime(sub[date_col], errors="coerce")
    sub = sub.dropna(subset=[date_col])
    if len(sub) < 3:
        return {"error": "not enough data"}

    series = sub.set_index(date_col)[value_col].resample(freq).sum()
    pct_change = series.pct_change().round(4)

    biggest_jump_period = pct_change.abs().idxmax() if pct_change.notna().any() else None

    return {
        "date_col": date_col,
        "value_col": value_col,
        "freq": freq,
        "periods": [str(p.date()) for p in series.index],
        "values": [round(float(v), 2) for v in series.values],
        "pct_change": [None if pd.isna(v) else round(float(v), 4) for v in pct_change.values],
        "biggest_jump_period": str(biggest_jump_period.date()) if biggest_jump_period is not None else None,
        "biggest_jump_pct": round(float(pct_change.loc[biggest_jump_period]) * 100, 2) if biggest_jump_period is not None else None,
    }
