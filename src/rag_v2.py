"""Phase 2 RAG: column-aware parsing + clause chunks + metadata tags.

Same commands as the baseline, stored in a separate collection so both can be compared:
    python src/rag_v2.py ingest
    python src/rag_v2.py ask "Is food spoilage covered?"
    python src/rag_v2.py ask-all          # same 10 questions -> results/v2_answers_*.md
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from chunker import chunk_all

PROJECT_DIR = Path(__file__).resolve().parent.parent
DB_DIR = PROJECT_DIR / "chroma_db"
RESULTS_DIR = PROJECT_DIR / "results"
COLLECTION = "clause_v2"
TOP_K = 6

load_dotenv(PROJECT_DIR / ".env")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")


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

    chunks = chunk_all(PROJECT_DIR)
    docs = [Document(page_content=c["text"], metadata=c["metadata"]) for c in chunks]
    ids = [f"{c['metadata']['source']}-p{c['metadata']['page']}-{i}" for i, c in enumerate(chunks)]
    store = get_store()
    store.reset_collection()
    store.add_documents(docs, ids=ids)
    print(f"Stored {len(docs)} clause chunks in collection '{COLLECTION}'")


PROMPT = """You answer questions from a restaurant owner about their Businessowners (BOP) insurance policy.

Rules:
- Use ONLY the context below. If it does not answer the question, say
  "I could not find this in the policy documents."
- Each context block starts with its form number, edition, and whether it is the
  base rulebook or an endorsement. An endorsement changes the rulebook, so when
  they disagree, the endorsement wins.
- Include every limit, sub-limit, deductible, exclusion and condition that applies.
- If blocks come from different editions of the same form, say which edition you used.
- Cite each claim as (form number edition, clause, page), for example
  (BP 07 78 07 13, e. Spoilage Coverage, p.2).

Context:
{context}

Question: {question}
Answer:"""


def answer(question, store):
    from langchain_openai import ChatOpenAI

    hits = store.similarity_search(question, k=TOP_K)
    context = "\n\n---\n\n".join(f"{h.page_content}\n(page {h.metadata['page']})" for h in hits)
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    reply = llm.invoke(PROMPT.format(context=context, question=question)).content
    sources = [f"{h.metadata['form_number']} {h.metadata['edition']} "
               f"[{h.metadata['section_path'].split(' > ')[-1][:40]}] p.{h.metadata['page']}"
               for h in hits]
    return reply, sources


def cmd_ask(args):
    reply, sources = answer(args.question, get_store())
    print(f"\n{reply}\n\nRetrieved:")
    for s in sources:
        print(" -", s)


def cmd_ask_all(args):
    questions = [q.strip() for q in (PROJECT_DIR / "questions.txt").read_text().splitlines()
                 if q.strip() and not q.startswith("#")]
    store = get_store()
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"v2_answers_{datetime.now():%Y%m%d_%H%M}.md"
    lines = [f"# Phase 2 answers ({datetime.now():%Y-%m-%d %H:%M})\n",
             f"Column-aware parsing, clause chunks with tags, top-k {TOP_K}, "
             f"models {EMBED_MODEL} / {CHAT_MODEL}\n"]
    for n, q in enumerate(questions, 1):
        print(f"[{n}/{len(questions)}] {q}")
        reply, sources = answer(q, store)
        lines += [f"\n## {n}. {q}\n", reply, "\n*Retrieved:*"]
        lines += [f"- {s}" for s in sources]
        lines += ["\n**Correct? (yes / partly / no):**  \n**What went wrong:**  \n"]
    out.write_text("\n".join(lines))
    print(f"\nSaved to {out}")


def main():
    p = argparse.ArgumentParser(description="Phase 2 RAG (clause chunks)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest")
    s = sub.add_parser("ask")
    s.add_argument("question")
    sub.add_parser("ask-all")
    args = p.parse_args()
    {"ingest": cmd_ingest, "ask": cmd_ask, "ask-all": cmd_ask_all}[args.cmd](args)


if __name__ == "__main__":
    main()
