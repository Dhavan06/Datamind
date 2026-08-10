"""
Explainer + question-generator agents.
Both are thin, single-purpose LLM calls - each takes structured JSON in and
returns plain-English text out. Kept separate from the orchestrator so each
has one job.
"""
import json
import os
from anthropic import Anthropic

MODEL = os.environ.get("DATAMIND_MODEL", "claude-sonnet-5")
client = Anthropic()


def explain(question: str, tool_results: list[dict]) -> str:
    system = (
        "You are the explainer agent in DataMind. You are given the real outputs of "
        "statistical/analytical tools that were run on a dataset. Write a short, plain-English "
        "answer to the user's question using ONLY these numbers - never invent figures. "
        "State the key finding first, cite the specific stat (e.g. p-value, percentage, r-squared) "
        "that supports it, and add one honest caveat about the analysis's limits (sample size, "
        "correlation vs causation, etc.) if relevant. 3-5 sentences, no headers, no bullet points."
    )
    payload = json.dumps(tool_results, default=str)[:6000]
    resp = client.messages.create(
        model=MODEL,
        max_tokens=400,
        system=system,
        messages=[{"role": "user", "content": f"Question: {question}\n\nTool results: {payload}"}],
    )
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def generate_questions(profile: dict) -> list[str]:
    system = (
        "You are the question-generator agent in DataMind. Given only a dataset's profile "
        "(columns, types, missingness, correlations - no row-level data), propose 4 specific, "
        "answerable analytical questions a user could ask about THIS dataset, using the real "
        "column names. Favor questions that point at something notable in the profile (a strong "
        "correlation, a column with missing data, a time column, categories with skewed counts). "
        "Respond with ONLY a JSON array of 4 strings, nothing else."
    )
    resp = client.messages.create(
        model=MODEL,
        max_tokens=400,
        system=system,
        messages=[{"role": "user", "content": json.dumps(profile, default=str)[:6000]}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    try:
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
        return json.loads(text)
    except Exception:
        return []
