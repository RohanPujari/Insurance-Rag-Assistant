"""Phase 4 RAG: search only the customer's own documents.

What is new compared with rag_v2:
  1. Customer profile  - we know the business (a restaurant serving alcohol), its rulebook
                         edition and its sticky notes (data/customer_profile.json).
  2. Metadata filter   - search only the customer's rulebook edition and their endorsements,
                         so two editions never get mixed up. Questions that compare
                         editions search both.
  3. Two-part search   - top rulebook chunks + top endorsement chunks, so a sticky note
                         that changes the rule is always in front of the model.
  4. Definitions       - a definition's parts ("a. Means", "b. Includes") stay in one chunk.
  5. Better answer rules - apply the rules to this business, say "shown in your
                         Declarations" instead of "not found", and refer claim payouts,
                         pricing and eligibility to a licensed agent.

    python src/rag_v3.py ingest
    python src/rag_v3.py ask "Is food spoilage covered?"
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

from chunker import chunk_all

PROJECT_DIR = Path(__file__).resolve().parent.parent
DB_DIR = PROJECT_DIR / "chroma_db"
COLLECTION = "clause_v3"
K_RULEBOOK = 4
K_ENDORSEMENT = 3

load_dotenv(PROJECT_DIR / ".env")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
PROFILE = json.loads((PROJECT_DIR / "data" / "customer_profile.json").read_text())

# Words that mean the customer is asking to compare editions, so we search both.
COMPARE_WORDS = re.compile(r"\b(edition|editions|older|previous|version|changed|change)\b", re.I)


def get_store():
    from langchain_chroma import Chroma
    from langchain_openai import OpenAIEmbeddings

    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is missing in .env")
    return Chroma(collection_name=COLLECTION,
                  embedding_function=OpenAIEmbeddings(model=EMBED_MODEL),
                  persist_directory=str(DB_DIR))


def cmd_ingest(args):
    from langchain_core.documents import Document

    chunks = chunk_all(PROJECT_DIR, merge_definitions=True)
    docs = [Document(page_content=c["text"], metadata=c["metadata"]) for c in chunks]
    ids = [f"{c['metadata']['source']}-p{c['metadata']['page']}-{i}" for i, c in enumerate(chunks)]
    store = get_store()
    store.reset_collection()
    store.add_documents(docs, ids=ids)
    print(f"Stored {len(docs)} chunks in collection '{COLLECTION}'")


def filters(question, profile=None):
    """Build the metadata filters for this customer and question.
    Returns (rulebook filter, endorsement filter or None if the customer has no endorsements)."""
    profile = profile or PROFILE
    form = profile["coverage_form"]
    if COMPARE_WORDS.search(question):
        rulebook = {"form_number": form["form_number"]}                 # all editions
    else:
        rulebook = {"$and": [{"form_number": form["form_number"]},
                             {"edition": form["edition"]}]}             # customer's edition
    ends = profile["endorsements"]
    endorsements = {"form_number": {"$in": ends}} if ends else None
    return rulebook, endorsements


def retrieve(question, store, profile=None):
    rulebook_f, endorse_f = filters(question, profile)
    hits = store.similarity_search_with_score(question, k=K_RULEBOOK, filter=rulebook_f)
    if endorse_f:
        hits += store.similarity_search_with_score(question, k=K_ENDORSEMENT, filter=endorse_f)
    hits = sorted(hits, key=lambda h: h[1])          # closest first
    return hits + endorsement_openings(hits, store)


def endorsement_openings(hits, store):
    """An endorsement's first clauses say WHEN it applies (for example 'only for premises
    shown in the Declarations'). Search often misses them because they do not mention the
    topic, so whenever an endorsement is retrieved we also attach its first two chunks."""
    from langchain_core.documents import Document

    have = {(d.metadata["form_number"], d.metadata.get("clause_index")) for d, _ in hits}
    forms = {d.metadata["form_number"] for d, _ in hits if d.metadata["doc_type"] == "endorsement"}
    extra = []
    for form in sorted(forms):
        got = store.get(where={"$and": [{"form_number": form}, {"clause_index": {"$lte": 1}}]})
        for text, meta in zip(got["documents"], got["metadatas"]):
            if (form, meta.get("clause_index")) not in have:
                extra.append((Document(page_content=text, metadata=meta), 1.0))
    return sorted(extra, key=lambda h: (h[0].metadata["form_number"], h[0].metadata["clause_index"]))


PROMPT = """You answer questions from a business owner about their own Businessowners (BOP) policy.

The customer:
- Business: {business}
- Coverage form: {form} edition {edition}
- Attached endorsements: {endorsements}
{facts}
Restaurant endorsements and whether THIS customer has them:
{catalog}

Rules:
- Use ONLY the context below, and apply it to THIS customer's business. For example, if an
  exclusion applies to businesses that serve alcohol, and this business serves alcohol, say it applies.
- Always include any exception that gives coverage back, such as sentences starting "But if ..."
  or "This exclusion does not apply to ...". Example: earthquake is excluded, but fire caused by
  an earthquake is covered.
- Each context block starts with its form number, edition, and whether it is the base rulebook
  or an endorsement. When an endorsement and the rulebook disagree, the endorsement wins.
- Include every limit, sub-limit, deductible, exclusion and condition that applies. Even in a
  short answer, end with a brief "Exclusions and conditions:" list (one short line each), for
  example what is not covered, what is not paid (such as fines or penalties), required
  maintenance, and whether the endorsement only applies when shown in the Declarations.
- If the policy says an amount is "shown in the Declarations": when the customer's policy facts
  above include that amount, give it and say it comes from their Declarations; otherwise say the
  exact amount is on their Declarations page. Do not say you could not find it.
- If the question is about a coverage that comes from an endorsement marked NOT ATTACHED, say
  their policy does not include that endorsement (name it, e.g. BP 07 79), so that coverage is
  not part of their policy, and offer to connect them with a licensed agent. Never say the
  customer has an endorsement that is marked NOT ATTACHED.
- When a coverage comes from an endorsement, name it by its form number (e.g. BP 07 78).
- If the question asks how much a claim will pay, whether the customer is eligible, or what
  something will cost: do not estimate. Briefly explain the rules that matter, then say a
  licensed agent or claims adjuster must decide, and offer to connect them.
- If the context truly does not cover the question, say "I could not find this in your policy
  documents" and offer to connect them with a licensed agent.
- Cite each claim as (form number edition, clause, page), for example
  (BP 07 78 07 13, e. Spoilage Coverage, p.2).

Context:
{context}

Question: {question}
Answer:"""


# What each restaurant endorsement adds. Used to tell the AI which ones this customer has.
ENDORSEMENT_CATALOG = {
    "BP 07 78": "Restaurants: reward payment, brands and labels, ordinance or law for equipment, "
                "lock replacement, spoilage coverage, food contamination coverage",
    "BP 07 79": "Restaurants - Customers' Autos: customers' cars left in the restaurant's care",
}


def catalog_for(profile):
    lines = []
    for form, what in ENDORSEMENT_CATALOG.items():
        status = "ATTACHED" if form in profile["endorsements"] else "NOT ATTACHED to this policy"
        lines.append(f"- {form} {what} -> {status}")
    return "\n".join(lines)


def build_prompt(question, hits, profile=None, facts=None):
    """facts: the customer's safe policy facts from the database (limits, dates, premium)."""
    profile = profile or PROFILE
    context = "\n\n---\n\n".join(f"{d.page_content}\n(page {d.metadata['page']})" for d, _ in hits)
    facts_block = ""
    if facts:
        shown = {k: v for k, v in facts.items() if v is not None and k != "endorsements"}
        facts_block = ("- Policy facts from their Declarations (exact numbers to use):\n  "
                       + json.dumps(shown) + "\n")
    return PROMPT.format(business=profile["business_type"],
                         form=profile["coverage_form"]["form_number"],
                         edition=profile["coverage_form"]["edition"],
                         endorsements=", ".join(profile["endorsements"]) or "none",
                         facts=facts_block, catalog=catalog_for(profile),
                         context=context, question=question)


def cmd_ask(args):
    from langchain_openai import ChatOpenAI

    hits = retrieve(args.question, get_store())
    reply = ChatOpenAI(model=CHAT_MODEL, temperature=0).invoke(
        build_prompt(args.question, hits)).content
    print(f"\n{reply}\n\nRetrieved:")
    for d, s in hits:
        print(f" - {d.metadata['form_number']} {d.metadata['edition']} "
              f"[{d.metadata['section_path'].split(' > ')[-1][:40]}] p.{d.metadata['page']}")


def main():
    p = argparse.ArgumentParser(description="Phase 4 RAG (customer-filtered search)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest")
    s = sub.add_parser("ask")
    s.add_argument("question")
    args = p.parse_args()
    {"ingest": cmd_ingest, "ask": cmd_ask}[args.cmd](args)


if __name__ == "__main__":
    main()
