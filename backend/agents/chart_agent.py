"""
Chart-spec agent
Deterministic rules that turn a specialist agent's result payload into a
Chart.js-ready spec. No LLM - just shape-matching.
"""


def spec_for(agent_name: str, result: dict) -> dict | None:
    if not result or "error" in result:
        return None

    if agent_name == "segment" and "segments" in result:
        segs = result["segments"][:10]
        return {
            "type": "bar",
            "labels": [s["segment"] for s in segs],
            "datasets": [{"label": result["value_col"], "data": [s["value"] for s in segs]}],
        }

    if agent_name == "trend" and "periods" in result:
        return {
            "type": "line",
            "labels": result["periods"],
            "datasets": [{"label": result["value_col"], "data": result["values"]}],
        }

    if agent_name == "stats_group" and "group_means" in result:
        return {
            "type": "bar",
            "labels": list(result["group_means"].keys()),
            "datasets": [{"label": f"mean {result['value_col']}", "data": list(result["group_means"].values())}],
        }

    if agent_name == "profiler" and "categorical_summary" in result:
        # pick first categorical column as an illustrative chart
        for col, counts in result["categorical_summary"].items():
            return {
                "type": "bar",
                "labels": list(counts.keys()),
                "datasets": [{"label": col, "data": list(counts.values())}],
            }

    return None
