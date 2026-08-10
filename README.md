# DataMind

A multi-agent analytics system. You ask a question about a dataset in plain
English; a team of specialist agents — some pure Python/stats, some LLM-driven —
plan the analysis, run it for real, and hand back a plain-English answer backed
by actual numbers.

## Architecture

```
frontend (dark UI, SSE client)
        |
        v
FastAPI backend
        |
        v
Orchestrator agent (Claude, tool-use)
   |-- decides which specialist agents to call, in what order
   v
Specialist agents (pure Python — no LLM, this is where the real computation happens)
   |-- Profiler      : schema, missingness, distributions, correlations (pandas)
   |-- Stats agent    : group comparison (t-test/ANOVA), correlation test, regression (scipy)
   |-- Anomaly agent  : IQR / z-score outlier detection
   |-- Trend agent    : time-series resampling + period-over-period change
   |-- Segment agent  : groupby aggregation and ranking
   |-- Chart agent     : deterministic rules -> Chart.js spec (no LLM)
   v
Explainer agent (Claude) — turns the specialist agents' raw numbers into a
   3-5 sentence answer, citing the actual statistic, never inventing figures
   v
Question-generator agent (Claude) — proposes follow-up questions from the
   dataset profile when a session starts
```

The key design decision: **the LLM never computes anything itself.** It plans
(orchestrator) and narrates (explainer/question-generator). Every number in
the final answer traces back to a specific scipy/pandas call you can point to
in code — which is what makes this defensible in an interview instead of "I
asked an LLM and it made something up."

## Project structure

```
backend/
  main.py              FastAPI app: session management + SSE streaming endpoint
  agents/
    profiler.py         pandas EDA
    stats_agent.py       scipy hypothesis tests + regression
    anomaly_agent.py     IQR / z-score outlier detection
    trend_agent.py       time-series aggregation
    segment_agent.py     groupby ranking
    chart_agent.py        result -> chart spec (rule-based)
    orchestrator.py       Claude tool-use loop that calls the above
    narrator.py            Claude calls for explanation + question generation
  data/demo_sales.csv   bundled synthetic retail dataset (1200 rows)
  requirements.txt
frontend/
  index.html            single-file dark UI (agent sidebar, streaming feed, charts)
```

## Running locally

```bash
cd backend
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
uvicorn main:app --reload --port 8000
```

Then open `frontend/index.html` directly in a browser (or serve it with
`python3 -m http.server 5500` from the `frontend/` folder). It talks to
`http://localhost:8000` by default — override with:

```html
<script>window.DATAMIND_API_BASE = "https://your-backend-url";</script>
```
added before the closing `</head>` tag, or just edit the `API_BASE` line at
the top of the `<script>` block in `index.html`.

## Deploying it live

**Backend — Render (free tier works for a portfolio demo):**
1. Push this repo to GitHub.
2. New Web Service on Render, point it at `backend/`.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Add environment variable `ANTHROPIC_API_KEY` with your key.
6. Optional: set `DATAMIND_RATE_LIMIT` (default 20) to cap questions per
   session so a public link can't run up your API bill, and
   `DATAMIND_MODEL` if you want to point at a different model than the
   default.

**Frontend — Netlify (you already have `dhavan.netlify.app`):**
1. Either deploy `frontend/` as its own Netlify site, or drop `index.html`
   into your existing portfolio site as a subpage (e.g. `/datamind/`).
2. Edit the `API_BASE` line in `index.html` to point at your Render URL.

**Cost control for a public demo:** each question makes 2-3 Claude calls
(orchestrator planning + tool loop + explainer). The rate limit in `main.py`
caps this per session; you can lower it, or swap `DATAMIND_MODEL` to a
cheaper/faster model for the public-facing demo.

## Interview talking points

- **Why multi-agent instead of one big prompt:** separating "decide what to
  compute" (LLM) from "compute it" (deterministic code) means the numbers in
  the answer are never hallucinated — you can literally point to the pandas/
  scipy call that produced each figure.
- **What each agent actually does:** be ready to name the 8-9 real agents and
  the one thing each is responsible for (see architecture diagram above).
- **Tool-use / function calling:** the orchestrator is a Claude tool-use loop
  — walk through `orchestrator.py`'s `TOOLS` schema and the loop that executes
  whatever the model calls.
- **Failure handling:** session creation degrades gracefully if the LLM call
  fails (see `_safe_questions` in `main.py`) — worth mentioning as a
  reliability decision, not just a demo detail.
- **What you'd do with more time:** swap in-memory sessions for Redis/S3 to
  survive server restarts and support concurrent users at scale; add more
  specialist agents (clustering, forecasting); support Excel/JSON in addition
  to CSV; add auth so it's not a fully open public API.

## Demo dataset

`backend/data/demo_sales.csv` is synthetic retail data with a few things
deliberately baked in so a first-time user's questions land on something
real: a promo-driven revenue spike in one region/category/month, ~4% missing
values in two columns, and a handful of extreme revenue outliers.
