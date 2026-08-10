"""
Orchestrator agent
Uses Claude's tool-use to decide which specialist agents to call for a given
natural-language question, executes them against the real dataframe, then
hands the results to the explainer agent for a narrative answer.

This is the piece that makes DataMind "agentic" rather than "a chatbot that
also does pandas": the LLM does not compute anything itself, it plans and
delegates, and every number in the final answer traces back to a specialist
agent's actual output.
"""
import json
import os
import pandas as pd
from anthropic import Anthropic

from agents import profiler, stats_agent, anomaly_agent, trend_agent, segment_agent, chart_agent

MODEL = os.environ.get("DATAMIND_MODEL", "claude-sonnet-5")

client = Anthropic()

TOOLS = [
    {
        "name": "compare_groups",
        "description": "Statistically compare a numeric column's mean across categories of another column (t-test for 2 groups, ANOVA for 3+).",
        "input_schema": {
            "type": "object",
            "properties": {
                "group_col": {"type": "string"},
                "value_col": {"type": "string"},
            },
            "required": ["group_col", "value_col"],
        },
    },
    {
        "name": "correlation_test",
        "description": "Pearson correlation with significance test between two numeric columns.",
        "input_schema": {
            "type": "object",
            "properties": {"col_a": {"type": "string"}, "col_b": {"type": "string"}},
            "required": ["col_a", "col_b"],
        },
    },
    {
        "name": "simple_regression",
        "description": "Fit a simple linear regression of target ~ predictor, returns slope, R-squared, p-value.",
        "input_schema": {
            "type": "object",
            "properties": {"target": {"type": "string"}, "predictor": {"type": "string"}},
            "required": ["target", "predictor"],
        },
    },
    {
        "name": "detect_anomalies",
        "description": "Detect outliers in a numeric column using IQR or z-score method.",
        "input_schema": {
            "type": "object",
            "properties": {
                "col": {"type": "string"},
                "method": {"type": "string", "enum": ["iqr", "zscore"]},
            },
            "required": ["col"],
        },
    },
    {
        "name": "analyze_trend",
        "description": "Aggregate a value column over time (monthly by default) and find the period with the biggest jump.",
        "input_schema": {
            "type": "object",
            "properties": {
                "date_col": {"type": "string"},
                "value_col": {"type": "string"},
                "freq": {"type": "string", "description": "pandas offset alias, e.g. 'D','W','ME'"},
            },
            "required": ["date_col", "value_col"],
        },
    },
    {
        "name": "segment_breakdown",
        "description": "Break a numeric column down by a categorical column (sum/mean/count) and rank segments.",
        "input_schema": {
            "type": "object",
            "properties": {
                "group_col": {"type": "string"},
                "value_col": {"type": "string"},
                "agg": {"type": "string", "enum": ["sum", "mean", "count"]},
            },
            "required": ["group_col", "value_col"],
        },
    },
]

TOOL_TO_AGENT = {
    "compare_groups": "stats_group",
    "correlation_test": "stats_corr",
    "simple_regression": "stats_reg",
    "detect_anomalies": "anomaly",
    "analyze_trend": "trend",
    "segment_breakdown": "segment",
}


def _run_tool(name: str, tool_input: dict, df: pd.DataFrame) -> dict:
    if name == "compare_groups":
        return stats_agent.compare_groups(df, tool_input["group_col"], tool_input["value_col"])
    if name == "correlation_test":
        return stats_agent.correlation_test(df, tool_input["col_a"], tool_input["col_b"])
    if name == "simple_regression":
        return stats_agent.simple_regression(df, tool_input["target"], tool_input["predictor"])
    if name == "detect_anomalies":
        return anomaly_agent.detect(df, tool_input["col"], tool_input.get("method", "iqr"))
    if name == "analyze_trend":
        return trend_agent.analyze(df, tool_input["date_col"], tool_input["value_col"], tool_input.get("freq", "ME"))
    if name == "segment_breakdown":
        return segment_agent.segment(df, tool_input["group_col"], tool_input["value_col"], tool_input.get("agg", "sum"))
    return {"error": f"unknown tool {name}"}


def answer_question(df: pd.DataFrame, question: str, profile: dict, on_step=None) -> dict:
    """
    Runs the orchestration loop. on_step(dict) is an optional callback fired
    each time an agent starts/finishes, so the caller (the API layer) can
    stream progress to the frontend.
    """
    steps = []

    def emit(step):
        steps.append(step)
        if on_step:
            on_step(step)

    emit({"agent": "orchestrator", "status": "planning", "detail": f'Routing: "{question}"'})

    system = (
        "You are the orchestrator agent in DataMind, a multi-agent data analysis system. "
        "You have access to specialist tools that run real statistical computations on the "
        "user's dataset. Given the dataset profile and the user's question, call the tools "
        "needed to answer it rigorously. Prefer 1-3 tool calls. Use exact column names from "
        "the profile. When you have enough evidence, stop calling tools and write nothing else - "
        "the explainer agent will compose the final answer from your tool results."
    )

    user_msg = (
        f"Dataset profile:\n{json.dumps(profile, default=str)[:6000]}\n\n"
        f"User question: {question}"
    )

    messages = [{"role": "user", "content": user_msg}]
    tool_results_log = []

    for _ in range(4):  # cap the tool-use loop
        resp = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=system,
            tools=TOOLS,
            messages=messages,
        )

        tool_uses = [b for b in resp.content if b.type == "tool_use"]
        if not tool_uses:
            break

        messages.append({"role": "assistant", "content": resp.content})
        tool_results_content = []

        for tu in tool_uses:
            agent_label = TOOL_TO_AGENT.get(tu.name, tu.name)
            emit({"agent": agent_label, "status": "running", "detail": f"{tu.name}({json.dumps(tu.input)})"})
            result = _run_tool(tu.name, tu.input, df)
            tool_results_log.append({"tool": tu.name, "input": tu.input, "result": result, "agent": agent_label})
            emit({"agent": agent_label, "status": "done", "result": result})
            tool_results_content.append({
                "type": "tool_result",
                "tool_use_id": tu.id,
                "content": json.dumps(result, default=str),
            })

        messages.append({"role": "user", "content": tool_results_content})

    chart = None
    for entry in reversed(tool_results_log):
        chart = chart_agent.spec_for(entry["agent"], entry["result"])
        if chart:
            break

    return {"steps": steps, "tool_results": tool_results_log, "chart": chart}
