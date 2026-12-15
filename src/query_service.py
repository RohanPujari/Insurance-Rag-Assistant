"""Query service (FastAPI): answers customers' questions.

Run:   uvicorn query_service:app --app-dir src --port 8000
Docs:  http://localhost:8000/docs

Endpoints
  POST /ask        {"question": "..."}  -> answer, path taken, citations, handoff ticket, latency
  GET  /policy     the customer's policy summary (safe fields only), for the side panel
  GET  /health

Who the customer is comes from the X-Policy-Number header. That header stands in for the
login session: in the web app step it is set by the server after login, never typed by the user.
Every request uses whichever index the ingestion service last activated.
"""

import json
import logging
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

import db
import index_registry

PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")
log = logging.getLogger("query")
logging.basicConfig(level=logging.INFO, format="%(message)s")

app = FastAPI(title="Insurance RAG - Query service")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)


def customer_or_404(policy_number):
    facts = db.get_policy_facts(policy_number)
    if facts is None:
        raise HTTPException(404, "Unknown policy number")
    return facts


@app.post("/ask")
def ask(req: AskRequest, x_policy_number: str = Header(...)):
    import graph_rag

    customer_or_404(x_policy_number)
    request_id = uuid.uuid4().hex[:8]
    index = index_registry.active_collection()
    started = time.perf_counter()
    final = graph_rag.run(req.question, x_policy_number)
    latency_ms = round((time.perf_counter() - started) * 1000)

    citations = []
    for d, _ in final.get("hits", []):
        m = d.metadata
        cite = {"form": f"{m['form_number']} {m['edition']}",
                "clause": m["section_path"].split(" > ")[-1] or "Endorsement title page",
                "page": m["page"]}
        if cite not in citations:
            citations.append(cite)

    # One structured log line per request: easy to search and to chart later (step 7).
    log.info(json.dumps({"event": "ask", "request_id": request_id, "policy": x_policy_number,
                         "route": final.get("route"), "index": index, "latency_ms": latency_ms,
                         "handoff": bool(final.get("handoff_ticket"))}))
    return {"request_id": request_id, "answer": final["answer"], "route": final.get("route"),
            "path": final.get("trace", []), "sources": citations,
            "handoff_ticket": final.get("handoff_ticket"), "index": index,
            "latency_ms": latency_ms}


@app.get("/policy")
def policy(x_policy_number: str = Header(...)):
    return customer_or_404(x_policy_number)


@app.get("/", include_in_schema=False)
def home():
    """Opening the bare address sends you to the interactive docs."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok", "active_index": index_registry.active_collection()}
