"""
Stats agent
Real inferential statistics: group comparisons (t-test/ANOVA), correlation
significance, and simple linear regression. scipy/statsmodels do the math -
no LLM involved in the computation itself.
"""
import pandas as pd
import numpy as np
from scipy import stats


def compare_groups(df: pd.DataFrame, group_col: str, value_col: str) -> dict:
    groups = [g.dropna().values for _, g in df.groupby(group_col)[value_col]]
    groups = [g for g in groups if len(g) > 1]
    labels = [name for name, g in df.groupby(group_col)[value_col] if len(g.dropna()) > 1]

    if len(groups) < 2:
        return {"error": "not enough groups with data"}

    means = {str(labels[i]): round(float(np.mean(groups[i])), 3) for i in range(len(groups))}

    if len(groups) == 2:
        stat, p = stats.ttest_ind(groups[0], groups[1], equal_var=False, nan_policy="omit")
        test_name = "Welch's t-test"
    else:
        stat, p = stats.f_oneway(*groups)
        test_name = "one-way ANOVA"

    return {
        "test": test_name,
        "group_col": group_col,
        "value_col": value_col,
        "group_means": means,
        "statistic": round(float(stat), 4),
        "p_value": round(float(p), 5),
        "significant_at_0.05": bool(p < 0.05),
    }


def correlation_test(df: pd.DataFrame, col_a: str, col_b: str) -> dict:
    sub = df[[col_a, col_b]].dropna()
    if len(sub) < 3:
        return {"error": "not enough paired data"}
    r, p = stats.pearsonr(sub[col_a], sub[col_b])
    return {
        "col_a": col_a,
        "col_b": col_b,
        "pearson_r": round(float(r), 4),
        "p_value": round(float(p), 5),
        "significant_at_0.05": bool(p < 0.05),
        "n": int(len(sub)),
    }


def simple_regression(df: pd.DataFrame, target: str, predictor: str) -> dict:
    sub = df[[target, predictor]].dropna()
    if len(sub) < 5:
        return {"error": "not enough data"}
    slope, intercept, r, p, se = stats.linregress(sub[predictor], sub[target])
    return {
        "target": target,
        "predictor": predictor,
        "slope": round(float(slope), 4),
        "intercept": round(float(intercept), 4),
        "r_squared": round(float(r ** 2), 4),
        "p_value": round(float(p), 5),
        "n": int(len(sub)),
    }
