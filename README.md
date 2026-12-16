# Restaurant Insurance RAG Assistant

A retrieval-augmented assistant that answers restaurant owners' questions about their own
small-business (BOP) insurance policy, with citations to the exact form, clause and page.
Pricing, eligibility and claim decisions are handed to a licensed agent with a prepared ticket.

**Two kinds of questions**

- **Inquiry** (already written in the documents or the policy record): answered by the assistant,
  with sources.
- **Decision** (claims, pricing, eligibility): routed to a licensed person. The assistant explains
  nothing it is not allowed to decide.

## How it works

```
question ─> load customer (database) ─> classify ─┬─ policy_facts ──── answer from database
                                                  ├─ coverage ──────── filtered search ─> answer ─┐
                                                  ├─ compare_editions ─ search both editions ─> compare ─┤
                                                  ├─ claim_pricing ──── handoff ticket to licensed agent │
                                                  └─ other ──────────── fallback                         │
                                       citation check (cited pages must be retrieved) <─────────────────┘
                                         ├─ ok -> reply   ├─ bad -> rewrite once   └─ still bad -> fallback
```

**Three data sources**

| Source | Stored in | Used for |
| --- | --- | --- |
| Rulebooks: Businessowners Coverage Form, 2025 and 2013-based editions | ChromaDB (vector) | Coverage rules, exclusions, definitions |
| Sticky notes: endorsements BP 07 78 (Restaurants) and BP 07 79 (Customers' Autos) | ChromaDB (vector) | Coverage added or changed for one customer |
| Customer and policy records (fake) | SQLite | Exact facts: dates, premium, payments, limits, edition, attached endorsements |

**Key techniques**

- **Column-aware PDF parsing** (PyMuPDF blocks ordered by column; footers removed). The forms are
  printed in two columns, and plain extraction mixed them up.
- **Clause-based chunking**: split at the policy's own headings (Section > A. > 1. > a.), one chunk
  per clause, each with a label (form, edition, section path) and metadata tags.
- **Per-customer metadata filtering**: search only the customer's rulebook edition and their own
  endorsements; endorsement opening clauses (when they apply) are always attached.
- **LangGraph workflow** with intent routing, a database tool, a citation check with one retry,
  licensed-agent handoff and a safe fallback.
- **Privacy**: the database lookup returns an allow-list of fields; tax ID and card details never
  reach the model. Tested with must-never-appear checks.
- **Zero-downtime re-indexing**: separate ingestion and query services (FastAPI). New indexes are
  built in the background, validated against test questions, then switched live; rollback is one call.

## Results

Automatic evaluation: retrieval check (did search return the clause that holds the answer), key-fact
check, and an LLM judge against a written answer key. An answer missing a key fact is capped at
"partly"; revealing forbidden text is always "wrong".

| Version | What changed | Original 10 (correct / partly / wrong) |
| --- | --- | --- |
| Baseline | Fixed 1,000-character chunks | 2 / 5 / 3 |
| Phase 2 | Column-aware parsing, clause chunks, labels | 3 / 4 / 3 |
| Phase 4 | Customer-filtered search, endorsements always included | 8 / 1 / 1 |
| Phase 5 | LangGraph routing, handoff, citation check | **9 / 1 / 0** |

| Question set (Phase 5) | Result |
| --- | --- |
| 21 questions not used while building | 19 correct, 1 partly, 1 wrong (both misses then fixed) |
| 11 customer-specific questions (database, editions, privacy) | 11 correct |

The LLM judge is not fully consistent on borderline answers, so scores can move by one between runs.
Written reviews of the first two versions are in `results/`.

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # add your OpenAI API key
```

1. **Download the policy PDFs** into the project folder (they are copyrighted, so not in this repo),
   from the [Missouri Farm Bureau BOP forms library](https://www.mofbinsurance.com/Main/BusinessOwnerPolicyForms):
   - `FBBP00030925.pdf` - Businessowners Coverage Form, 09 25 edition
   - `FBBP00030713_0318.pdf` - Businessowners Coverage Form, older edition (listed under History)
   - `BP07780713.pdf` - Restaurants endorsement
   - `BP07790713.pdf` - Restaurants - Loss Or Damage To Customers' Autos
2. **Create the fake customer database:** `python src/db.py`
3. **Build the index:** `python src/rag_v3.py ingest`

**Try it**

```bash
streamlit run app.py                                   # evaluation app: Auto eval, Ask, Chunks
python src/graph_rag.py --policy BOP-DEMO-0002 "When does my policy expire?"
python src/evaluate.py v4 --unseen                     # score the 21 unseen questions
```

**Run the customer web page and the services**

Set `ADMIN_KEY` and `SESSION_SECRET` in `.env` (any long random strings), then:

```bash
uvicorn query_service:app  --app-dir src --port 8000   # customer page at http://localhost:8000
uvicorn ingest_service:app --app-dir src --port 8001   # staff-only: needs the X-Admin-Key header
```

Log in with a demo account, for example `owner@bellacucina.example` / `demo1234`
(Bella Cucina, Sunrise Cafe and Smokestack BBQ have accounts). The other customers create one on
the sign-up page by proving they own the policy: policy number plus the last 4 digits of the
business tax ID, for example `BOP-DEMO-0004` with `7890`.
Interactive API docs are at `/docs` on each port.

| Who | Where | What |
| --- | --- | --- |
| Customers | Web page (`web/index.html`, served by the query service) | Log in, chat about their policy, policy card with renewal countdown and key figures |
| Staff | Streamlit app, tabs Index (admin) and Handoff tickets | Rebuild, validate, switch or roll back the search index; work the agent queue |

**Security**

- Customers log in with email and password (PBKDF2 hashes); a signed, HTTP-only session cookie
  identifies them. The policy number never comes from the question or the request body.
- Sign-up is only for existing policyholders and checks ownership against the policy record;
  the tax ID is never shown or sent to the model.
- Five failed logins (or failed ownership checks) lock that email or policy for 10 minutes.
  Tampered session cookies are rejected.
- The ingestion service rejects every request without the admin key.
- Claim, pricing and eligibility questions create a ticket in the database for a licensed agent.

## Project structure

```
src/
  parse_pdf.py        column-aware PDF reading, footer removal
  chunker.py          clause-based chunking, labels and metadata
  naive_rag.py        baseline (fixed-size chunks)
  rag_v2.py           clause chunks
  rag_v3.py           customer-filtered search and answer rules
  graph_rag.py        LangGraph workflow (routing, database tool, citation check, handoff)
  db.py               SQLite customer and policy records, safe lookup
  index_registry.py   which vector collection is live
  ingest_service.py   FastAPI ingestion service (build, validate, switch, roll back)
  query_service.py    FastAPI query service: login, sessions, /ask, serves the web page
  evaluate.py         automatic evaluation
  pipeline.py         shared code for the app and the evaluator
eval/                 answer keys: original 10, 21 unseen, 11 customer questions
web/index.html        customer web page (chat, policy card)
app.py                Streamlit app: evaluation, plus admin tabs for the index and handoff tickets
```

## Notes

- Customer data is fake and generated by `src/db.py`.
- The policy forms are © Insurance Services Office and are used here for learning only.
- Not insurance advice. Coverage decisions are made by licensed professionals.
