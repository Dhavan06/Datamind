"""
Auto-analysis agent
Runs the moment a dataset is loaded (demo or upload) - no question needed.
Deliberately rule-based (not LLM-decided) about *which* specialists to run,
so the multi-agent workup is guaranteed to happen every time, deterministically,
regardless of how the LLM orchestrator would have planned it. The LLM is only
used afterward, to narrate what the specialists found.
"""
import pandas as pd
from agents import stats_agent, anomaly_agent, trend_agent, segment_agent, chart_agent

REVENUE_LIKE = ("revenue", "sales", "profit", "amount", "total", "value", "cost", "price")


def _pick_primary_numeric(profile: dict) -> str | None:
    numeric_cols = profile.get("numeric_cols", [])
    if not numeric_cols:
        return None
    # priority order matters more than column position - "revenue" should win
    # over "unit_price" even if unit_price appears first in the dataframe
    for keyword in REVENUE_LIKE:
        for col in numeric_cols:
            if keyword in col.lower():
                return col
    # fall back to the numeric column with the largest std (most "interesting" spread)
    summary = profile.get("numeric_summary", {})
    if summary:
        return max(summary, key=lambda c: summary[c].get("std", 0))
    return numeric_cols[0]


def run(df: pd.DataFrame, profile: dict, on_step=None) -> dict:
    steps = []
    tool_results = []

    def emit(step):
        steps.append(step)
        if on_step:
            on_step(step)

    numeric_cols = profile.get("numeric_cols", [])
    categorical_cols = [c for c in profile.get("categorical_cols", []) if df[c].nunique() <= 15]
    datetime_cols = profile.get("datetime_cols", [])
    primary_numeric = _pick_primary_numeric(profile)

    emit({"agent": "orchestrator", "status": "planning",
          "detail": "New dataset loaded — dispatching specialist agents automatically"})

    # 1. Anomaly detection on the primary numeric column
    if primary_numeric:
        emit({"agent": "anomaly", "status": "running", "detail": f"detect_anomalies({primary_numeric})"})
        result = anomaly_agent.detect(df, primary_numeric)
        tool_results.append({"tool": "detect_anomalies", "input": {"col": primary_numeric}, "result": result, "agent": "anomaly"})
        emit({"agent": "anomaly", "status": "done", "result": result})

    # 2. Strongest correlation, if any
    top_corr = profile.get("top_correlations") or []
    if top_corr:
        a, b, r = top_corr[0]
        emit({"agent": "stats_corr", "status": "running", "detail": f"correlation_test({a}, {b})"})
        result = stats_agent.correlation_test(df, a, b)
        tool_results.append({"tool": "correlation_test", "input": {"col_a": a, "col_b": b}, "result": result, "agent": "stats_corr"})
        emit({"agent": "stats_corr", "status": "done", "result": result})

    # 3. Trend over time, if a datetime column exists
    if datetime_cols and primary_numeric:
        date_col = datetime_cols[0]
        emit({"agent": "trend", "status": "running", "detail": f"analyze_trend({date_col}, {primary_numeric})"})
        result = trend_agent.analyze(df, date_col, primary_numeric, "ME")
        tool_results.append({"tool": "analyze_trend", "input": {"date_col": date_col, "value_col": primary_numeric}, "result": result, "agent": "trend"})
        emit({"agent": "trend", "status": "done", "result": result})

    # 4. Segment breakdown by the first low-cardinality categorical column
    if categorical_cols and primary_numeric:
        group_col = categorical_cols[0]
        emit({"agent": "segment", "status": "running", "detail": f"segment_breakdown({group_col}, {primary_numeric})"})
        result = segment_agent.segment(df, group_col, primary_numeric, "sum")
        tool_results.append({"tool": "segment_breakdown", "input": {"group_col": group_col, "value_col": primary_numeric}, "result": result, "agent": "segment"})
        emit({"agent": "segment", "status": "done", "result": result})

    # 5. Statistical group comparison, if there's a second categorical column (or reuse the first)
    if categorical_cols and primary_numeric:
        group_col = categorical_cols[0]
        emit({"agent": "stats_group", "status": "running", "detail": f"compare_groups({group_col}, {primary_numeric})"})
        result = stats_agent.compare_groups(df, group_col, primary_numeric)
        tool_results.append({"tool": "compare_groups", "input": {"group_col": group_col, "value_col": primary_numeric}, "result": result, "agent": "stats_group"})
        emit({"agent": "stats_group", "status": "done", "result": result})

    # 6. Simple regression - explain the primary metric using the numeric column most correlated with it
    other_numeric = [c for c in numeric_cols if c != primary_numeric]
    if primary_numeric and other_numeric:
        predictor = None
        for a, b, r in top_corr:
            if primary_numeric in (a, b):
                predictor = b if a == primary_numeric else a
                break
        if predictor is None:
            predictor = other_numeric[0]
        emit({"agent": "stats_reg", "status": "running", "detail": f"simple_regression({primary_numeric} ~ {predictor})"})
        result = stats_agent.simple_regression(df, primary_numeric, predictor)
        tool_results.append({"tool": "simple_regression", "input": {"target": primary_numeric, "predictor": predictor}, "result": result, "agent": "stats_reg"})
        emit({"agent": "stats_reg", "status": "done", "result": result})

    # pick a chart to headline the report - prefer trend, then segment, then group stats
    chart = None
    for agent_name in ("trend", "segment", "stats_group"):
        for entry in tool_results:
            if entry["agent"] == agent_name:
                chart = chart_agent.spec_for(agent_name, entry["result"])
                if chart:
                    break
        if chart:
            break

    return {"steps": steps, "tool_results": tool_results, "chart": chart}
