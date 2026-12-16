"""Query service (FastAPI): the customer-facing API and web page.

Run:   uvicorn query_service:app --app-dir src --port 8000
Open:  http://localhost:8000        (customer page)
Docs:  http://localhost:8000/docs   (API)

Endpoints
  GET  /           customer web page (web/index.html)
  POST /register   existing policyholder creates an account (policy number + last 4 of tax ID)
  POST /login      {"email", "password"} -> sets a signed session cookie
  POST /logout
  GET  /me         the logged-in customer's policy summary (safe fields only)
  POST /ask        {"question"} -> answer, path taken, sources, handoff ticket, latency
  GET  /health

Who the customer is comes ONLY from the session cookie set at login, never from the request
body or the question. For local API testing, set ALLOW_DEV_HEADER=1 to also accept an
X-Policy-Number header.
"""

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import Cookie, FastAPI, Header, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import db
import index_registry

PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")
log = logging.getLogger("query")
logging.basicConfig(level=logging.INFO, format="%(message)s")

# Sessions are signed with this secret. If it is not set, a random one is made at start-up
# (everyone is logged out when the service restarts, which is fine for a demo).
SECRET = (os.getenv("SESSION_SECRET") or secrets.token_hex(32)).encode()
SESSION_HOURS = 8
COOKIE_SECURE = os.getenv("COOKIE_SECURE") == "1"        # set to 1 when served over HTTPS
ALLOW_DEV_HEADER = os.getenv("ALLOW_DEV_HEADER") == "1"
MAX_LOGIN_ATTEMPTS, LOGIN_WINDOW_S = 5, 600              # 5 failed tries per 10 minutes

app = FastAPI(title="Insurance RAG - Query service")
_failed_logins = defaultdict(deque)                     # email -> times of failed attempts


# ---------------------------------------------------------------- sessions
def make_token(policy_number):
    body = base64.urlsafe_b64encode(json.dumps(
        {"p": policy_number, "exp": int(time.time()) + SESSION_HOURS * 3600}).encode()).decode()
    sig = hmac.new(SECRET, body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def read_token(token):
    try:
        body, sig = token.rsplit(".", 1)
        good = hmac.new(SECRET, body.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, good):
            return None
        data = json.loads(base64.urlsafe_b64decode(body))
        return data["p"] if data["exp"] > time.time() else None
    except (ValueError, KeyError, TypeError):
        return None


def current_policy(session: Optional[str], x_policy_number: Optional[str]):
    policy = read_token(session) if session else None
    if policy is None and ALLOW_DEV_HEADER and x_policy_number:
        policy = x_policy_number
    if policy is None:
        raise HTTPException(401, "Please log in")
    if db.get_policy_facts(policy) is None:
        raise HTTPException(404, "Unknown policy number")
    return policy


# ---------------------------------------------------------------- pages and auth
@app.get("/", include_in_schema=False)
def home():
    return FileResponse(PROJECT_DIR / "web" / "index.html")


class LoginRequest(BaseModel):
    email: str = Field(..., max_length=200)
    password: str = Field(..., max_length=200)


@app.post("/login")
def login(req: LoginRequest, response: Response):
    email = req.email.strip().lower()
    attempts = _failed_logins[email]
    now = time.time()
    while attempts and now - attempts[0] > LOGIN_WINDOW_S:
        attempts.popleft()
    if len(attempts) >= MAX_LOGIN_ATTEMPTS:
        raise HTTPException(429, "Too many attempts. Try again in 10 minutes.")
    policy = db.verify_login(email, req.password)
    if policy is None:
        attempts.append(now)
        raise HTTPException(401, "That email and password don't match. Check both and try again.")
    attempts.clear()
    response.set_cookie("session", make_token(policy), httponly=True, samesite="lax",
                        secure=COOKIE_SECURE, max_age=SESSION_HOURS * 3600)
    facts = db.get_policy_facts(policy)
    log.info(json.dumps({"event": "login", "policy": policy}))
    return {"name": facts["name"]}


class RegisterRequest(BaseModel):
    policy_number: str = Field(..., max_length=40)
    tax_id_last4: str = Field(..., max_length=10)
    email: str = Field(..., max_length=200)
    password: str = Field(..., max_length=200)


def too_many(key):
    attempts = _failed_logins[key]
    now = time.time()
    while attempts and now - attempts[0] > LOGIN_WINDOW_S:
        attempts.popleft()
    return len(attempts) >= MAX_LOGIN_ATTEMPTS


@app.post("/register")
def register(req: RegisterRequest, response: Response):
    """Existing policyholders create a web account by proving they own the policy."""
    key = "register:" + req.policy_number.strip().upper()
    if too_many(key):
        raise HTTPException(429, "Too many attempts for this policy. Try again in 10 minutes.")
    policy, error = db.register(req.policy_number, req.tax_id_last4, req.email, req.password)
    if error:
        if "match" in error:                  # only failed ownership checks count as guesses
            _failed_logins[key].append(time.time())
        raise HTTPException(400, error)
    response.set_cookie("session", make_token(policy), httponly=True, samesite="lax",
                        secure=COOKIE_SECURE, max_age=SESSION_HOURS * 3600)
    log.info(json.dumps({"event": "register", "policy": policy}))
    return {"name": db.get_policy_facts(policy)["name"]}


@app.post("/logout")
def logout(response: Response):
    response.delete_cookie("session")
    return {"ok": True}


@app.get("/me")
def me(session: Optional[str] = Cookie(None), x_policy_number: Optional[str] = Header(None)):
    return db.get_policy_facts(current_policy(session, x_policy_number))


# ---------------------------------------------------------------- questions
class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)


@app.post("/ask")
def ask(req: AskRequest, session: Optional[str] = Cookie(None),
        x_policy_number: Optional[str] = Header(None)):
    import graph_rag

    policy = current_policy(session, x_policy_number)
    request_id = uuid.uuid4().hex[:8]
    index = index_registry.active_collection()
    started = time.perf_counter()
    final = graph_rag.run(req.question, policy)
    latency_ms = round((time.perf_counter() - started) * 1000)

    # Mark which retrieved clauses the answer actually cites, so the page can show those first.
    cited_refs = {(f, e, int(p)) for f, e, p in graph_rag.CITATION.findall(final["answer"])}
    sources = []
    for d, _ in final.get("hits", []):
        m = d.metadata
        pages = range(int(m["page"]), int(m.get("page_end") or m["page"]) + 1)
        cite = {"form": f"{m['form_number']} {m['edition']}",
                "clause": m["section_path"].split(" > ")[-1] or "Endorsement title page",
                "page": m["page"],
                "cited": any((m["form_number"], m["edition"], p) in cited_refs for p in pages)}
        if cite not in sources:
            sources.append(cite)
    sources.sort(key=lambda c: not c["cited"])
    if final.get("trace") and final["trace"][-1] == "fallback":
        sources = []          # no answer was given, so there is nothing to point to

    ticket = final.get("handoff_ticket")
    ticket_id = db.save_ticket(ticket) if ticket else None

    # One structured log line per request: easy to search and to chart later.
    log.info(json.dumps({"event": "ask", "request_id": request_id, "policy": policy,
                         "route": final.get("route"), "index": index, "latency_ms": latency_ms,
                         "ticket_id": ticket_id}))
    return {"request_id": request_id, "answer": final["answer"], "route": final.get("route"),
            "path": final.get("trace", []), "sources": sources, "ticket_id": ticket_id,
            "index": index, "latency_ms": latency_ms}


@app.get("/health")
def health():
    return {"status": "ok", "active_index": index_registry.active_collection()}
