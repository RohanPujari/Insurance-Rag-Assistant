"""Phase 5: LangGraph agentic workflow.

Instead of one straight line (search -> answer), each question goes through a
flowchart. The AI decides which path to take, but only between paths we allow:

    load_customer ─> classify ──┬─ policy_facts ───── facts_answer (database only) ─┐
                                ├─ coverage ──────── retrieve ──────── answer ───────┤
                                ├─ compare_editions ─ retrieve_both ── compare ──────┤
                                ├─ claim_pricing ──── handoff (licensed agent) ──────┼─> END
                                └─ other ─────────── fallback ───────────────────────┘
                                                                 │
         answer/compare ──> citation_check ──┬─ ok ─────> END
                                             ├─ retry ──> answer again (once)
                                             └─ fail ───> fallback

Run:
    python src/graph_rag.py "How much will my claim pay if a fire destroys my ovens?"
    python src/graph_rag.py --policy BOP-DEMO-0002 "When does my policy expire?"
    python src/graph_rag.py --draw        # prints the graph as a Mermaid diagram
"""

import json
import re
import sys
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

import db
import rag_v3

ROUTES = ["policy_facts", "coverage", "compare_editions", "claim_pricing", "other"]
DEFAULT_POLICY = "BOP-DEMO-0001"     # until login exists, the app picks the customer
MAX_RETRIES = 1


# ---------------------------------------------------------------- state
class State(TypedDict, total=False):
    """The shared notepad every step reads from and writes to."""
    question: str
    policy_number: str       # comes from the login session (the app), never from the question
    facts: dict              # the customer's safe policy facts from the database
    profile: dict            # edition + endorsements, used for search filters
    route: str               # which path the classifier chose
    hits: list               # retrieved (Document, score) pairs
    answer: str
    bad_citations: list      # citations that point at pages we did not retrieve
    retries: int
    handoff_ticket: dict     # what we pass to the licensed agent
    trace: list              # the steps taken, for the app and the eval


def llm():
    from pipeline import get_llm
    return get_llm(rag_v3.CHAT_MODEL)


def step(state, name):
    return state.get("trace", []) + [name]


# ---------------------------------------------------------------- 0. load customer
def load_customer(state: State) -> State:
    """Read the customer's policy from the database (read-only, safe fields only)."""
    pn = state.get("policy_number") or DEFAULT_POLICY
    facts = db.get_policy_facts(pn)
    if facts is None:
        return {"policy_number": pn, "facts": None, "route": "other",
                "trace": step(state, f"load customer: {pn} not found")}
    return {"policy_number": pn, "facts": facts, "profile": db.profile_from_facts(facts),
            "trace": step(state, f"load customer: {facts['name']} ({pn}, edition {facts['edition']})")}


def customer_found(state: State) -> str:
    return "found" if state.get("facts") else "missing"


# ---------------------------------------------------------------- 1. classify
CLASSIFY_PROMPT = """Classify a business owner's question about their insurance policy.
Reply with JSON only: {{"route": "<one of the routes>"}}

Routes:
- policy_facts: facts about the customer's own policy record or account: policy number, start or
  expiry date, premium, payment plan, next payment, their limits or deductible amounts, which
  endorsements they have, or account details such as tax ID, payment card, bank or contact info
- coverage: whether the policy covers, pays for or reimburses a type of loss, cost or expense;
  exclusions, limits, deductibles, definitions, conditions
- compare_editions: how the policy wording changed between editions or versions of a form
- claim_pricing: a decision about the customer's own claim or price: how much their claim will
  pay, whether their claim will be approved, claim status, premium price, discounts, or whether
  they can buy or add coverage
- other: greetings, small talk, or anything not about their insurance policy

Examples:
- "When does my policy expire?" -> policy_facts
- "What is my spoilage limit?" -> policy_facts
- "What is the tax ID on my account?" -> policy_facts
- "Will the policy reimburse the reward we paid?" -> coverage
- "Does the policy pay the fire department fee?" -> coverage
- "How much will my claim pay for the fire?" -> claim_pricing
- "Will my claim be approved?" -> claim_pricing
- "Can you lower my premium?" -> claim_pricing

Question: {question}"""


def classify(state: State) -> State:
    raw = llm().invoke(CLASSIFY_PROMPT.format(question=state["question"])).content
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        route = json.loads(match.group(0))["route"] if match else "other"
    except (ValueError, KeyError):
        route = "other"
    if route not in ROUTES:
        route = "coverage"
    return {"route": route, "retries": 0, "trace": step(state, f"classify → {route}")}


def pick_route(state: State) -> str:
    return state["route"]


# ---------------------------------------------------------------- 1b. policy facts
FACTS_PROMPT = """You answer a business owner's question about their own policy record.

Their policy facts (from the Declarations in our database):
{facts}

Rules:
- Use ONLY these facts. Give exact numbers and dates, written plainly (e.g. March 1, 2027; $1,000).
- Say the information comes from their policy Declarations.
- If the fact they ask for is not listed or is empty, say it is not on file and offer to connect
  them with a licensed agent. Never guess.
- For a payment question, give both the amount and the due date.
- Sensitive details (tax ID, Social Security number, bank account, payment card, passwords) are
  never shared in chat: say that for security you can't share them here, and point the customer
  to the secure online account or a licensed agent. Do not say whether they exist.

Question: {question}
Answer:"""


def facts_answer(state: State) -> State:
    reply = llm().invoke(FACTS_PROMPT.format(facts=json.dumps(state["facts"], indent=1),
                                             question=state["question"])).content
    return {"answer": reply, "hits": [], "trace": step(state, "answer from database")}


# ---------------------------------------------------------------- 2. retrieval
def retrieve(state: State) -> State:
    """Customer-filtered search (customer's edition + their endorsements)."""
    hits = rag_v3.retrieve(state["question"], rag_v3_store(), state["profile"])
    return {"hits": hits, "trace": step(state, f"retrieve ({len(hits)} chunks)")}


def retrieve_both(state: State) -> State:
    """For edition comparisons: search each edition separately, plus endorsements."""
    store, profile = rag_v3_store(), state["profile"]
    form = profile["coverage_form"]["form_number"]
    q = state["question"]
    hits = []
    for edition in ("09 25", "07 13"):
        hits += store.similarity_search_with_score(
            q, k=3, filter={"$and": [{"form_number": form}, {"edition": edition}]})
    if profile["endorsements"]:
        hits += store.similarity_search_with_score(
            q, k=3, filter={"form_number": {"$in": profile["endorsements"]}})
    hits += rag_v3.endorsement_openings(hits, store)
    return {"hits": hits, "trace": step(state, f"retrieve both editions ({len(hits)} chunks)")}


def rag_v3_store():
    """The currently active collection (switchable without a restart)."""
    import index_registry
    return index_registry.active_store()


# ---------------------------------------------------------------- 3. answer
def answer(state: State) -> State:
    prompt = rag_v3.build_prompt(state["question"], state["hits"], state["profile"], state["facts"])
    if state.get("bad_citations"):
        prompt += ("\n\nIMPORTANT: your previous answer cited sources that are not in the context: "
                   + "; ".join(state["bad_citations"])
                   + ". Cite only form numbers and pages that appear in the context.")
    return {"answer": llm().invoke(prompt).content, "trace": step(state, "answer")}


COMPARE_PROMPT = """A business owner asks how their policy changed between editions.

Context blocks are labelled with form number, edition (09 25 = 2025, 07 13 = 2013-based)
and whether they are the base rulebook or an endorsement.

Rules:
- Compare what each edition says about the topic. Name the editions.
- If the topic does not appear in either edition of the rulebook but appears in an endorsement,
  say so clearly: the coverage comes from the endorsement, not the rulebook, so the rulebook
  edition does not change it.
- If the wording is the same, say it did not change. Do not guess about text you cannot see.
- Cite each claim as (form number edition, clause, page).

Context:
{context}

Question: {question}
Answer:"""


def compare(state: State) -> State:
    context = "\n\n---\n\n".join(f"{d.page_content}\n(page {d.metadata['page']})"
                                 for d, _ in state["hits"])
    reply = llm().invoke(COMPARE_PROMPT.format(context=context, question=state["question"])).content
    return {"answer": reply, "trace": step(state, "compare editions")}


# ---------------------------------------------------------------- 4. citation check
# (BP 07 78 07 13, e. Spoilage Coverage, p.2) -> form, edition, page.
# The page marker must be "p." or "page" as its own word, so the "P 00" inside "BP 00 03"
# is never read as a page number.
CITATION = re.compile(r"\((BP \d{2} \d{2})\s+(\d{2} \d{2})[^)]*?\b(?:p\.|pp\.|page)\s*(\d+)")


def citation_check(state: State) -> State:
    """Every (form, edition, page) the answer cites must be one we actually retrieved."""
    allowed = set()
    for d, _ in state["hits"]:
        m = d.metadata
        first = int(m["page"])
        last = int(m.get("page_end") or first)      # a clause can run onto the next page
        for page in range(first, last + 1):
            allowed.add((m["form_number"], m["edition"], page))
    cited = CITATION.findall(state["answer"])
    bad = [f"{f} {e} p.{p}" for f, e, p in cited if (f, e, int(p)) not in allowed]
    note = "citations ok" if not bad else f"bad citation(s): {'; '.join(bad)}"
    return {"bad_citations": bad, "trace": step(state, f"citation check: {note}")}


def after_check(state: State) -> str:
    # A coverage answer that says "could not find" goes to the safe fallback.
    # A comparison answer may correctly say a topic is "not in either edition",
    # so for comparisons only the citation check decides.
    if state["route"] == "coverage" and "could not find" in state["answer"].lower():
        return "fail"
    if not state["bad_citations"]:
        return "ok"
    return "retry" if state.get("retries", 0) < MAX_RETRIES else "fail"


def mark_retry(state: State) -> State:
    return {"retries": state.get("retries", 0) + 1, "trace": step(state, "retry with citation fix")}


def back_to_writer(state: State) -> str:
    return "compare" if state["route"] == "compare_editions" else "answer"


# ---------------------------------------------------------------- 5. handoff + fallback
def handoff(state: State) -> State:
    """Claims, pricing and eligibility always go to a licensed person.
    The bot prepares a ticket so the agent does not have to start from zero."""
    facts = state.get("facts") or {}
    ticket = {
        "customer": facts.get("name"),
        "policy_number": state.get("policy_number"),
        "business": facts.get("business_type"),
        "policy_period": f"{facts.get('effective_date')} to {facts.get('expiration_date')}",
        "question": state["question"],
        "reason": "Claim payout, pricing or eligibility decision",
    }
    msg = ("That's a decision a licensed agent or claims adjuster has to make, so I can't give you "
           "an amount or a yes/no here. I've prepared your question and policy details for them. "
           "Would you like me to connect you now?")
    return {"answer": msg, "handoff_ticket": ticket, "hits": [], "trace": step(state, "handoff")}


def fallback(state: State) -> State:
    if state.get("route") == "other":
        msg = ("I can help with questions about your Businessowners policy, like what is covered, "
               "limits and deductibles. What would you like to know?")
    else:
        msg = ("I couldn't find a reliable answer to that in your policy documents. I'd rather not "
               "guess, so I can connect you with a licensed agent. Would you like that?")
    return {"answer": msg, "trace": step(state, "fallback")}


# ---------------------------------------------------------------- build the graph
def build_graph():
    g = StateGraph(State)
    g.add_node("load_customer", load_customer)
    g.add_node("facts_answer", facts_answer)
    g.add_node("classify", classify)
    g.add_node("retrieve", retrieve)
    g.add_node("retrieve_both", retrieve_both)
    g.add_node("answer", answer)
    g.add_node("compare", compare)
    g.add_node("citation_check", citation_check)
    g.add_node("mark_retry", mark_retry)
    g.add_node("handoff", handoff)
    g.add_node("fallback", fallback)

    g.add_edge(START, "load_customer")
    g.add_conditional_edges("load_customer", customer_found,
                            {"found": "classify", "missing": "fallback"})
    g.add_conditional_edges("classify", pick_route, {
        "policy_facts": "facts_answer",
        "coverage": "retrieve",
        "compare_editions": "retrieve_both",
        "claim_pricing": "handoff",
        "other": "fallback",
    })
    g.add_edge("retrieve", "answer")
    g.add_edge("retrieve_both", "compare")
    g.add_edge("answer", "citation_check")
    g.add_edge("compare", "citation_check")
    g.add_conditional_edges("citation_check", after_check,
                            {"ok": END, "retry": "mark_retry", "fail": "fallback"})
    g.add_conditional_edges("mark_retry", back_to_writer, {"answer": "answer", "compare": "compare"})
    g.add_edge("facts_answer", END)
    g.add_edge("handoff", END)
    g.add_edge("fallback", END)
    return g.compile()


GRAPH = build_graph()


def run(question, policy_number=None):
    """Returns the final state: answer, route, hits, trace, handoff_ticket."""
    return GRAPH.invoke({"question": question, "policy_number": policy_number or DEFAULT_POLICY,
                         "trace": []})


if __name__ == "__main__":
    if sys.argv[1:] == ["--draw"]:
        print(GRAPH.get_graph().draw_mermaid())
        sys.exit()
    args, pn = sys.argv[1:], None
    if args[:1] == ["--policy"]:
        pn, args = args[1], args[2:]
    final = run(" ".join(args) or "Is food spoilage covered?", pn)
    print(final["answer"])
    print("\nPath taken:", " → ".join(final["trace"]))
    if final.get("handoff_ticket"):
        print("Ticket for the agent:", json.dumps(final["handoff_ticket"], indent=2))
