import io
import json
import os
import time
import uuid
from queue import Queue, Empty
from threading import Thread

import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from agents import profiler, orchestrator, narrator, auto_analysis

app = FastAPI(title="DataMind API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to your frontend origin before going public
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store: {session_id: {"df": DataFrame, "profile": dict}}
# Fine for a portfolio demo; swap for Redis/S3 if you expect real concurrent traffic.
SESSIONS: dict[str, dict] = {}

DEMO_PATH = os.path.join(os.path.dirname(__file__), "data", "demo_sales.csv")

# very light rate limiting per session so a public link can't run up your API bill
RATE_LIMIT_QUESTIONS_PER_SESSION = int(os.environ.get("DATAMIND_RATE_LIMIT", "20"))


def _load_session(session_id: str, df: pd.DataFrame):
    prof = profiler.run(df)
    SESSIONS[session_id] = {"df": df, "profile": prof, "asked": 0}
    return prof


def _safe_questions(prof: dict) -> list[str]:
    try:
        return narrator.generate_questions(prof)
    except Exception:
        # LLM call failed (e.g. no API key configured) - degrade gracefully,
        # the rest of the app still works without suggested-question chips.
        return []


@app.post("/api/session/demo")
def start_demo_session():
    df = pd.read_csv(DEMO_PATH, parse_dates=["order_date"])
    session_id = str(uuid.uuid4())
    prof = _load_session(session_id, df)
    questions = _safe_questions(prof)
    return {"session_id": session_id, "profile": prof, "suggested_questions": questions}


@app.post("/api/session/upload")
async def start_upload_session(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Only CSV files are supported right now.")
    raw = await file.read()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(400, "File too large (15MB limit for the demo).")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(400, f"Could not parse CSV: {e}")

    session_id = str(uuid.uuid4())
    prof = _load_session(session_id, df)
    questions = _safe_questions(prof)
    return {"session_id": session_id, "profile": prof, "suggested_questions": questions}


@app.get("/api/analyze/stream")
def analyze_stream(session_id: str):
    """
    Kicks off the automatic multi-agent workup on a freshly loaded dataset -
    no question required. Streams each specialist agent's progress via SSE,
    same shape as /api/ask/stream, then a final synthesized overview.
    """
    if session_id not in SESSIONS:
        raise HTTPException(404, "Session not found - start a session first.")
    sess = SESSIONS[session_id]

    q: Queue = Queue()

    def on_step(step):
        q.put({"type": "step", **step})

    def worker():
        try:
            result = auto_analysis.run(sess["df"], sess["profile"], on_step=on_step)
            if result["tool_results"]:
                on_step({"agent": "explainer", "status": "running", "detail": "Synthesizing an overview from all agent findings"})
                try:
                    answer = narrator.explain(
                        "Give an overview of the most important findings in this dataset.",
                        result["tool_results"],
                    )
                except Exception:
                    answer = "Automatic analysis finished - the specialist agents' findings are above. (Narrative summary unavailable - check your Anthropic API key.)"
                on_step({"agent": "explainer", "status": "done"})
            else:
                answer = "This dataset didn't have enough structure (numeric/categorical/date columns) for the automatic workup - try asking a specific question instead."
            q.put({"type": "answer", "text": answer, "chart": result.get("chart")})
        except Exception as e:
            q.put({"type": "error", "detail": str(e)})
        finally:
            q.put(None)

    Thread(target=worker, daemon=True).start()

    def event_gen():
        while True:
            try:
                item = q.get(timeout=60)
            except Empty:
                break
            if item is None:
                break
            yield f"data: {json.dumps(item, default=str)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/api/ask/stream")
def ask_stream(session_id: str, question: str):
    if session_id not in SESSIONS:
        raise HTTPException(404, "Session not found - start a session first.")
    sess = SESSIONS[session_id]
    if sess["asked"] >= RATE_LIMIT_QUESTIONS_PER_SESSION:
        raise HTTPException(429, "Question limit reached for this demo session.")
    sess["asked"] += 1

    q: Queue = Queue()

    def on_step(step):
        q.put({"type": "step", **step})

    def worker():
        try:
            result = orchestrator.answer_question(sess["df"], question, sess["profile"], on_step=on_step)
            if result["tool_results"]:
                on_step({"agent": "explainer", "status": "running", "detail": "Composing the answer"})
                answer = narrator.explain(question, result["tool_results"])
                on_step({"agent": "explainer", "status": "done"})
            else:
                answer = "I couldn't find a tool that directly answers that - try asking about a specific column, comparison, or trend."
            q.put({"type": "answer", "text": answer, "chart": result.get("chart")})
        except Exception as e:
            q.put({"type": "error", "detail": str(e)})
        finally:
            q.put(None)

    Thread(target=worker, daemon=True).start()

    def event_gen():
        while True:
            try:
                item = q.get(timeout=60)
            except Empty:
                break
            if item is None:
                break
            yield f"data: {json.dumps(item, default=str)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/api/health")
def health():
    return {"status": "ok"}
