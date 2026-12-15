"""Ingestion service (FastAPI): build, validate and switch vector indexes.

Run:   uvicorn ingest_service:app --app-dir src --port 8001
Docs:  http://localhost:8001/docs

Endpoints
  POST /ingest              build a NEW collection from the PDFs in the background
  GET  /jobs/{job_id}       progress of a build (chunking -> embedding -> validating -> done)
  GET  /indexes             which collection is active, and which exist
  POST /activate/{name}     switch the live index (also used to roll back)
  GET  /health

All endpoints except /health need the X-Admin-Key header (value of ADMIN_KEY in .env).

The live chatbot keeps answering from the old collection while a new one is built.
A new collection only becomes active if enough test questions still find their clause.
"""

import hmac
import json
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

import index_registry
import rag_v3
from chunker import CATALOG, chunk_all

PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")
log = logging.getLogger("ingest")
logging.basicConfig(level=logging.INFO, format="%(message)s")



def require_admin(x_admin_key: str = Header(None)):
    """Staff only: every endpoint that reads or changes indexes needs the ADMIN_KEY header."""
    expected = os.getenv("ADMIN_KEY")
    if not expected:
        raise HTTPException(503, "ADMIN_KEY is not set on the server")
    if not x_admin_key or not hmac.compare_digest(x_admin_key, expected):
        raise HTTPException(401, "Admin key required")


app = FastAPI(title="Insurance RAG - Ingestion service")
JOBS = {}            # job_id -> status dict (in memory; a real system would use a database)


class IngestRequest(BaseModel):
    activate: bool = Field(True, description="Make the new index live if it passes validation")
    min_pass_rate: float = Field(0.8, ge=0, le=1,
                                 description="Share of test questions that must find their clause")


def validation_questions():
    """Test questions whose answer clause we know (from the answer keys)."""
    items = []
    for name in ("gold.json", "gold_holdout.json"):
        path = PROJECT_DIR / "eval" / name
        if path.exists():
            items += [q for q in json.loads(path.read_text()) if q.get("evidence")]
    return items


def validate(store):
    """Retrieval-only check (no answer generation, so it is cheap)."""
    from evaluate import check_retrieval

    results = []
    for item in validation_questions():
        hits = rag_v3.retrieve(item["question"], store)
        chunks = [{"text": d.page_content, "meta": d.metadata} for d, _ in hits]
        results.append({"id": item["id"], "found": bool(check_retrieval(item, chunks))})
    found = sum(r["found"] for r in results)
    return {"checked": len(results), "found": found,
            "pass_rate": round(found / len(results), 3) if results else 0.0,
            "missed": [r["id"] for r in results if not r["found"]]}


def build(job_id, name, activate, min_pass_rate):
    job = JOBS[job_id]
    try:
        job["status"] = "chunking"
        chunks = chunk_all(PROJECT_DIR, merge_definitions=True)
        per_doc = {}
        for c in chunks:
            per_doc[c["metadata"]["source"]] = per_doc.get(c["metadata"]["source"], 0) + 1
        missing = [d for d in CATALOG if not per_doc.get(d)]
        if missing:
            raise RuntimeError(f"No chunks for: {', '.join(missing)}")
        job["chunks"] = len(chunks)
        job["chunks_per_document"] = per_doc

        job["status"] = "embedding"
        from langchain_core.documents import Document
        store = index_registry.store_for(name)
        docs = [Document(page_content=c["text"], metadata=c["metadata"]) for c in chunks]
        ids = [f"{c['metadata']['source']}-p{c['metadata']['page']}-{i}" for i, c in enumerate(chunks)]
        for start in range(0, len(docs), 100):                      # in batches
            store.add_documents(docs[start:start + 100], ids=ids[start:start + 100])
            job["embedded"] = min(start + 100, len(docs))

        job["status"] = "validating"
        job["validation"] = report = validate(store)
        passed = report["pass_rate"] >= min_pass_rate
        if activate and passed:
            index_registry.set_active(name, note=f"pass rate {report['pass_rate']}")
            job["activated"] = True
        else:
            job["activated"] = False
        job["status"] = "done" if passed else "failed_validation"
    except Exception as exc:                                       # report, never crash the service
        job["status"] = "error"
        job["error"] = str(exc)
    job["finished_at"] = datetime.now().isoformat(timespec="seconds")
    log.info(json.dumps({"event": "ingest_finished", "job": job_id, **{k: job.get(k) for k in (
        "collection", "status", "chunks", "activated")}}))


@app.post("/ingest", dependencies=[Depends(require_admin)])
def ingest(req: IngestRequest, background: BackgroundTasks):
    name = f"policies_{datetime.now():%Y%m%d_%H%M%S}"
    job_id = uuid.uuid4().hex[:8]
    JOBS[job_id] = {"job_id": job_id, "collection": name, "status": "queued",
                    "started_at": datetime.now().isoformat(timespec="seconds"),
                    "live_index_meanwhile": index_registry.active_collection()}
    background.add_task(build, job_id, name, req.activate, req.min_pass_rate)
    return JOBS[job_id]


@app.get("/jobs/{job_id}", dependencies=[Depends(require_admin)])
def job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown job")
    return JOBS[job_id]


@app.get("/indexes", dependencies=[Depends(require_admin)])
def indexes():
    return {"active": index_registry.active_collection(),
            "collections": index_registry.list_collections()}


@app.post("/activate/{name}", dependencies=[Depends(require_admin)])
def activate(name: str):
    if name not in index_registry.list_collections():
        raise HTTPException(404, f"No collection named {name}")
    previous = index_registry.active_collection()
    index_registry.set_active(name, note=f"manual switch from {previous}")
    return {"active": name, "previous": previous}


@app.get("/", include_in_schema=False)
def home():
    """Opening the bare address sends you to the interactive docs."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok", "active_index": index_registry.active_collection()}
