"""
Profiler agent
Runs pure pandas EDA: schema, missingness, distributions, correlations.
No LLM calls here - this is the "real analysis" layer.
"""
import pandas as pd
import numpy as np


def run(df: pd.DataFrame) -> dict:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64[ns]"]).columns.tolist()

    # try to detect date-like string columns too
    import warnings
    for col in df.columns:
        if col not in datetime_cols and col not in numeric_cols:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    parsed = pd.to_datetime(df[col], errors="raise", format="mixed")
                if parsed.notna().mean() > 0.9:
                    datetime_cols.append(col)
                    if col in categorical_cols:
                        categorical_cols.remove(col)
            except Exception:
                pass

    missing = df.isna().sum()
    missing_pct = (missing / len(df) * 100).round(2)

    numeric_summary = {}
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        numeric_summary[col] = {
            "mean": round(float(s.mean()), 3),
            "median": round(float(s.median()), 3),
            "std": round(float(s.std()), 3),
            "min": round(float(s.min()), 3),
            "max": round(float(s.max()), 3),
        }

    categorical_summary = {}
    for col in categorical_cols:
        vc = df[col].value_counts().head(8)
        categorical_summary[col] = {str(k): int(v) for k, v in vc.items()}

    corr = {}
    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr(numeric_only=True).round(3)
        # flatten to strongest pairs
        pairs = []
        for i, a in enumerate(numeric_cols):
            for b in numeric_cols[i + 1:]:
                val = corr_matrix.loc[a, b]
                if pd.notna(val):
                    pairs.append((a, b, float(val)))
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        corr = pairs[:8]

    return {
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "datetime_cols": datetime_cols,
        "missing": {k: {"count": int(missing[k]), "pct": float(missing_pct[k])} for k in df.columns if missing[k] > 0},
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "top_correlations": corr,
    }
