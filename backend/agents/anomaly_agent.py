"""
Anomaly agent
IQR-based and z-score outlier detection on numeric columns.
"""
import pandas as pd
import numpy as np


def detect(df: pd.DataFrame, col: str, method: str = "iqr") -> dict:
    s = df[col].dropna()
    if len(s) < 5:
        return {"error": "not enough data"}

    if method == "iqr":
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = s[(s < lower) | (s > upper)]
    else:
        z = (s - s.mean()) / s.std()
        outliers = s[z.abs() > 3]
        lower, upper = float(s.mean() - 3 * s.std()), float(s.mean() + 3 * s.std())

    out_rows = df.loc[outliers.index]
    sample = out_rows.head(5).to_dict(orient="records")
    # make json-safe
    for row in sample:
        for k, v in row.items():
            if isinstance(v, (pd.Timestamp,)):
                row[k] = str(v)
            elif isinstance(v, (np.integer,)):
                row[k] = int(v)
            elif isinstance(v, (np.floating,)):
                row[k] = round(float(v), 3)

    return {
        "column": col,
        "method": method,
        "bounds": {"lower": round(float(lower), 3), "upper": round(float(upper), 3)},
        "n_outliers": int(len(outliers)),
        "pct_of_data": round(len(outliers) / len(s) * 100, 2),
        "sample_rows": sample,
    }
