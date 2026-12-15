"""Evaluation app for the restaurant insurance RAG.

Run from the project folder:
    streamlit run app.py

Tabs:
  Ask        - ask one question, see the answer and the chunks it used
  Test set   - run the 10 test questions, mark each answer, save the score
  Chunks     - compare how the old and new chunking cut the policy (no API calls)
"""

import csv
import os
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

import naive_rag  # noqa: E402
import rag_v2     # noqa: E402

RESULTS_DIR = PROJECT_DIR / "results"
VERSIONS = {
    "Baseline (fixed 1,000-char chunks)": "baseline",
    "Phase 2 (clause chunks + labels)": "v2",
    "Phase 4 (customer-filtered search)": "v3",
    "Phase 5 (LangGraph workflow)": "v4",
}
VERDICTS = ["not marked", "correct", "partly", "wrong"]

st.set_page_config(page_title="Insurance RAG eval", layout="wide")


# ---------------------------------------------------------------- helpers
from pipeline import run_question  # noqa: E402
import evaluate  # noqa: E402


def chunk_title(c):
    m = c["meta"]
    if "form_number" in m:
        where = m["section_path"].split(" > ")[-1][:60]
        return f"{m['form_number']} {m['edition']} ({m['doc_type']}) · {where} · p.{m['page']}"
    return f"{m['source']} · p.{m['page']}"


def show_chunks(chunks):
    for i, c in enumerate(chunks, 1):
        with st.expander(f"{i}. {chunk_title(c)}  —  distance {c['distance']}"):
            st.text(c["text"])


def load_questions():
    return [q.strip() for q in (PROJECT_DIR / "questions.txt").read_text().splitlines()
            if q.strip() and not q.startswith("#")]


def api_ready():
    if not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY is missing. Add it to the .env file in the project folder.")
        return False
    return True


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Insurance RAG eval")
chosen = st.sidebar.multiselect("Versions to compare", list(VERSIONS), default=list(VERSIONS))
k = st.sidebar.slider("Chunks retrieved (top-k)", 2, 10, 6)
QSETS = {"Original 10 questions": "original", "21 new unseen questions": "unseen",
         "Customer questions (own policy)": "customer"}
qset_label = st.sidebar.radio("Question set for Auto eval", list(QSETS))
qset = QSETS[qset_label]
import db  # noqa: E402
customers = {f"{name} ({pn})": pn for pn, name in db.list_policies()}
customer_label = st.sidebar.selectbox("Customer (for the Ask tab, Phase 5 only)", list(customers))
policy_number = customers[customer_label]
st.sidebar.caption("Run `python src/naive_rag.py ingest`, `python src/rag_v2.py ingest` and "
                   "`python src/rag_v3.py ingest` once before using the other tabs. "
                   "top-k applies to Baseline and Phase 2 only.")

tab_auto, tab_ask, tab_test, tab_chunks, tab_index, tab_tickets = st.tabs(
    ["Auto eval", "Ask", "Test set (mark by hand)", "Chunks", "Index (admin)", "Handoff tickets"])

# ---------------------------------------------------------------- Auto eval tab
with tab_auto:
    st.subheader("Automatic scoring against the answer key")
    st.caption("For each test question: did search find the right clause, does the answer "
               "contain the key facts, and does an AI judge rate it correct / partly / wrong "
               "against the reference answer in the answer key (eval/gold.json or eval/gold_holdout.json).")
    if st.button("Run automatic evaluation", type="primary", disabled=not chosen) and api_ready():
        rows = []
        for name in chosen:
            bar = st.progress(0.0, text=name)
            rows += evaluate.evaluate(VERSIONS[name], k=k,
                                      progress=lambda p, msg, b=bar: b.progress(p, text=msg),
                                      question_set=qset)
        st.session_state["auto_rows"] = rows
        st.session_state["auto_file"] = evaluate.save(rows, qset).name

    rows = st.session_state.get("auto_rows")
    if rows:
        st.success(f"Saved to results/{st.session_state['auto_file']}")
        summary = evaluate.summarize(rows)
        cols = st.columns(len(summary))
        for col, (v, s) in zip(cols, summary.items()):
            with col:
                st.markdown(f"**{v}**")
                a, b, c, d = st.columns(4)
                a.metric("Correct", s["correct"])
                b.metric("Partly", s["partly"])
                c.metric("Wrong", s["wrong"])
                d.metric("Retrieval", f"{s['retrieval found']}/{s['retrieval checked']}")
        icon = {"correct": "✅", "partly": "🟡", "wrong": "❌"}
        st.dataframe(
            [{"#": r["id"], "Version": r["version"], "Verdict": f"{icon[r['verdict']]} {r['verdict']}",
              "Why": r["reason"], "Path": r.get("route", ""), "Right clause found": r["retrieval"], "Key facts": r["facts"],
              "Missing": r["missing_facts"], "Question": r["question"]} for r in rows],
            hide_index=True, use_container_width=True)
        with st.expander("Full answers"):
            for r in rows:
                st.markdown(f"**{r['version']} · {r['id']}. {r['question']}** — {r['verdict']}")
                st.write(r["answer"])
                st.divider()

# ---------------------------------------------------------------- Ask tab
with tab_ask:
    st.subheader("Ask one question")
    preset = st.selectbox("Pick a test question, or type your own below", [""] + load_questions())
    question = st.text_input("Question", value=preset)
    with st.expander(f"Policy summary for {customer_label} (straight from the database)"):
        st.json(db.get_policy_facts(policy_number))
    if st.button("Ask", type="primary", disabled=not question or not chosen) and api_ready():
        cols = st.columns(len(chosen))
        for col, name in zip(cols, chosen):
            with col:
                st.markdown(f"**{name}**")
                with st.spinner("Thinking..."):
                    reply, chunks, info = run_question(VERSIONS[name], question, k,
                                                       policy_number=policy_number)
                if info.get("trace"):
                    st.info("Path taken: " + " → ".join(info["trace"]))
                st.write(reply)
                if info.get("handoff_ticket"):
                    st.caption("Ticket prepared for the licensed agent:")
                    st.json(info["handoff_ticket"])
                st.caption("Chunks it used (click to open):")
                show_chunks(chunks)

# ---------------------------------------------------------------- Test set tab
with tab_test:
    st.subheader("Run the test questions and mark the answers")
    questions = load_questions()
    st.caption(f"{len(questions)} questions from questions.txt · each version costs "
               f"{len(questions)} model calls per run")

    if st.button("Run test set", type="primary", disabled=not chosen) and api_ready():
        results = {}
        bar = st.progress(0.0)
        total = len(questions) * len(chosen)
        done = 0
        for name in chosen:
            for q in questions:
                results[(name, q)] = run_question(VERSIONS[name], q, k)
                done += 1
                bar.progress(done / total, text=f"{name}: {q[:60]}")
        st.session_state["results"] = results
        st.session_state["run_versions"] = chosen
        st.session_state["run_time"] = datetime.now()

    results = st.session_state.get("results")
    if results:
        run_versions = st.session_state["run_versions"]
        for n, q in enumerate(questions, 1):
            st.markdown(f"### {n}. {q}")
            cols = st.columns(len(run_versions))
            for col, name in zip(cols, run_versions):
                with col:
                    reply, chunks, info = results[(name, q)]
                    st.markdown(f"**{name}**")
                    st.write(reply)
                    st.radio("Verdict", VERDICTS, horizontal=True, key=f"v|{name}|{q}")
                    st.text_input("Note", key=f"n|{name}|{q}", placeholder="What went wrong?")
                    with st.expander("Chunks used"):
                        show_chunks(chunks)
            st.divider()

        # score summary
        st.markdown("### Score")
        summary = []
        for name in run_versions:
            marks = [st.session_state.get(f"v|{name}|{q}", "not marked") for q in questions]
            summary.append({"Version": name, **{v: marks.count(v) for v in VERDICTS[1:]},
                            "not marked": marks.count("not marked")})
        st.dataframe(summary, hide_index=True, use_container_width=True)

        if st.button("Save marks to results folder"):
            RESULTS_DIR.mkdir(exist_ok=True)
            out = RESULTS_DIR / f"eval_{st.session_state['run_time']:%Y%m%d_%H%M}.csv"
            with out.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["version", "question", "verdict", "note", "answer", "chunks"])
                for name in run_versions:
                    for q in questions:
                        reply, chunks, info = results[(name, q)]
                        w.writerow([name, q,
                                    st.session_state.get(f"v|{name}|{q}", ""),
                                    st.session_state.get(f"n|{name}|{q}", ""),
                                    reply, " | ".join(chunk_title(c) for c in chunks)])
            st.success(f"Saved {out.name}")

# ---------------------------------------------------------------- Chunks tab
with tab_chunks:
    st.subheader("How each version cut the policy")
    st.caption("No API calls. Type a word to see every chunk that contains it.")


    @st.cache_data
    def baseline_chunks():
        return [{"text": c.page_content, "meta": c.metadata}
                for c in naive_rag.load_and_chunk()]


    @st.cache_data
    def v2_chunks():
        from chunker import chunk_all
        return [{"text": c["text"], "meta": c["metadata"]} for c in chunk_all(PROJECT_DIR)]


    old, new = baseline_chunks(), v2_chunks()
    a, b = st.columns(2)
    a.metric("Baseline chunks", len(old))
    b.metric("Phase 2 chunks", len(new))

    word = st.text_input("Word or phrase", value="Spoilage Coverage")
    if word:
        hits_old = [c for c in old if word.lower() in c["text"].lower()]
        hits_new = [c for c in new if word.lower() in c["text"].lower()]
        a, b = st.columns(2)
        with a:
            st.markdown(f"**Baseline: {len(hits_old)} chunks**")
            for c in hits_old[:15]:
                with st.expander(f"{c['meta']['source']} · p.{c['meta']['page']} · "
                                 f"{len(c['text'])} chars"):
                    st.text(c["text"])
        with b:
            st.markdown(f"**Phase 2: {len(hits_new)} chunks**")
            for c in hits_new[:15]:
                m = c["meta"]
                with st.expander(f"{m['form_number']} {m['edition']} · "
                                 f"{m['section_path'].split(' > ')[-1][:50]} · p.{m['page']} · "
                                 f"{len(c['text'])} chars"):
                    st.text(c["text"])


# ---------------------------------------------------------------- Index (admin) tab
INGEST_URL = os.getenv("INGEST_URL", "http://localhost:8001")


def admin_call(method, path, **kw):
    """Call the ingestion service with the admin key. Returns (data, error_message)."""
    import httpx
    key = os.getenv("ADMIN_KEY")
    if not key:
        return None, "ADMIN_KEY is not set in .env, so the admin tools are locked."
    try:
        r = httpx.request(method, INGEST_URL + path, headers={"X-Admin-Key": key}, timeout=30, **kw)
    except httpx.HTTPError:
        return None, (f"The ingestion service isn't reachable at {INGEST_URL}. Start it with: "
                      "uvicorn ingest_service:app --app-dir src --port 8001")
    if r.status_code >= 400:
        return None, f"{r.status_code}: {r.json().get('detail', r.text)}"
    return r.json(), None


with tab_index:
    st.subheader("Search index")
    st.caption("Build a new index in the background while customers keep using the current one. "
               "It goes live only if enough test questions still find their clause.")
    data, err = admin_call("GET", "/indexes")
    if err:
        st.warning(err)
    else:
        st.metric("Live index", data["active"])
        others = [c for c in data["collections"] if c != data["active"]]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Rebuild from the PDFs**")
            min_rate = st.slider("Minimum pass rate to go live", 0.5, 1.0, 0.8, 0.05)
            if st.button("Start rebuild", type="primary"):
                job, err = admin_call("POST", "/ingest", json={"activate": True, "min_pass_rate": min_rate})
                if err:
                    st.error(err)
                else:
                    st.session_state["job_id"] = job["job_id"]
                    st.success(f"Building {job['collection']}. Customers stay on {job['live_index_meanwhile']}.")
            if st.session_state.get("job_id"):
                job, err = admin_call("GET", f"/jobs/{st.session_state['job_id']}")
                if job:
                    st.write(f"Status: **{job['status']}**")
                    if job.get("validation"):
                        v = job["validation"]
                        st.write(f"Validation: {v['found']} of {v['checked']} questions found their clause "
                                 f"({v['pass_rate']:.0%}). Went live: {'yes' if job.get('activated') else 'no'}")
                    if job.get("error"):
                        st.error(job["error"])
                    st.button("Refresh status")
        with c2:
            st.markdown("**Switch or roll back**")
            if others:
                target = st.selectbox("Other indexes", others)
                if st.button(f"Make {target} live"):
                    res, err = admin_call("POST", f"/activate/{target}")
                    st.error(err) if err else st.success(f"{res['active']} is live (was {res['previous']}).")
            else:
                st.write("No other indexes yet.")

# ---------------------------------------------------------------- Handoff tickets tab
with tab_tickets:
    st.subheader("Questions sent to a licensed agent")
    show = st.radio("Show", ["open", "resolved", "all"], horizontal=True)
    tickets = db.list_tickets(None if show == "all" else show)
    if not tickets:
        st.write("No tickets here. Claim, pricing and eligibility questions from customers appear here.")
    for t in tickets:
        with st.container(border=True):
            st.markdown(f"**Ticket {t['ticket_id']}** · {t['customer']} ({t['policy_number']}) · {t['created_at']}")
            st.write(t["question"])
            st.caption(t["reason"] or "")
            if t["status"] == "open" and st.button("Mark resolved", key=f"res{t['ticket_id']}"):
                db.set_ticket_status(t["ticket_id"], "resolved")
                st.rerun()
