"""
Segment agent
Groupby aggregation to compare cohorts/segments on a metric.
"""
import pandas as pd
import numpy as np


def segment(df: pd.DataFrame, group_col: str, value_col: str, agg: str = "sum") -> dict:
    if group_col not in df.columns or value_col not in df.columns:
        return {"error": "column not found"}

    g = df.groupby(group_col)[value_col].agg(agg).sort_values(ascending=False)
    total = g.sum()

    result = []
    for name, val in g.items():
        result.append({
            "segment": str(name),
            "value": round(float(val), 2),
            "share_pct": round(float(val) / total * 100, 2) if total else 0.0,
        })

    return {
        "group_col": group_col,
        "value_col": value_col,
        "agg": agg,
        "segments": result,
        "top_segment": result[0]["segment"] if result else None,
    }
