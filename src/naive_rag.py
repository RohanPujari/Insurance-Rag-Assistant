"""Phase 1: naive RAG baseline for the restaurant insurance assistant.

This version is simple on purpose. It uses fixed-size chunks and no metadata
filters, so we can see where a basic RAG breaks on real policy PDFs.

Commands (run from the project folder):
    python src/naive_rag.py inspect          # no API key needed: shows how the PDFs get chunked
    python src/naive_rag.py ingest           # embeds the chunks into ChromaDB
    python src/naive_rag.py ask "Is food spoilage covered?"
    python src/naive_rag.py ask-all          # runs every question in questions.txt
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

PROJECT_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = PROJECT_DIR            # the PDFs sit in the project folder itself
DB_DIR = PROJECT_DIR / "chroma_db"
RESULTS_DIR = PROJECT_DIR / "results"
COLLECTION = "naive_baseline"

CHUNK_SIZE = 1000      # characters per chunk (deliberately naive)
CHUNK_OVERLAP = 100
TOP_K = 4              # chunks retrieved per question

load_dotenv(PROJECT_DIR / ".env")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")


def load_and_chunk():
    """Load every PDF page and cut it into fixed-size chunks."""
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs found in {PDF_DIR}")

    pages = []
    for pdf in pdfs:
        reader = PdfReader(str(pdf))
        docs = [
            Document(page_content=page.extract_text() or "",
                     metadata={"source": pdf.name, "page": n})
            for n, page in enumerate(reader.pages, start=1)
        ]
        pages.extend(docs)
        print(f"Loaded {pdf.name}: {len(docs)} pages")

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(pages)
    print(f"\n{len(pages)} pages -> {len(chunks)} chunks "
          f"(size {CHUNK_SIZE}, overlap {CHUNK_OVERLAP})")
    return chunks


def get_store():
    from langchain_chroma import Chroma
    from langchain_openai import OpenAIEmbeddings

    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is missing. Copy .env.example to .env and add your key.")
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=OpenAIEmbeddings(model=EMBED_MODEL),
        persist_directory=str(DB_DIR),
    )


def cmd_inspect(args):
    """Show what the chunks look like, without calling any API."""
    chunks = load_and_chunk()
    for i in args.show:
        if i >= len(chunks):
            continue
        c = chunks[i]
        print(f"\n--- chunk {i} | {c.metadata['source']} p.{c.metadata['page']} "
              f"| {len(c.page_content)} chars ---")
        print(c.page_content)


def cmd_ingest(args):
    chunks = load_and_chunk()
    store = get_store()
    store.reset_collection()  # start clean so re-running does not duplicate chunks
    ids = [f"{c.metadata['source']}-p{c.metadata['page']}-{i}" for i, c in enumerate(chunks)]
    store.add_documents(chunks, ids=ids)
    print(f"Stored {len(chunks)} chunks in {DB_DIR}")


PROMPT = """You answer questions about a restaurant's business insurance policy.
Use ONLY the context below. If the context does not contain the answer, say
"I could not find this in the policy documents." Cite the source file and page
for every claim, like (FBBP00030925.pdf p.12).

Context:
{context}

Question: {question}
Answer:"""


def answer(question, store):
    from langchain_openai import ChatOpenAI

    hits = store.similarity_search(question, k=TOP_K)
    context = "\n\n".join(
        f"[{h.metadata['source']} p.{h.metadata['page']}]\n{h.page_content}" for h in hits
    )
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    reply = llm.invoke(PROMPT.format(context=context, question=question)).content
    sources = [f"{h.metadata['source']} p.{h.metadata['page']}" for h in hits]
    return reply, sources


def cmd_ask(args):
    reply, sources = answer(args.question, get_store())
    print(f"\n{reply}\n\nRetrieved chunks: {', '.join(sources)}")


def cmd_ask_all(args):
    questions = [q.strip() for q in (PROJECT_DIR / "questions.txt").read_text().splitlines()
                 if q.strip() and not q.startswith("#")]
    store = get_store()
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"baseline_answers_{datetime.now():%Y%m%d_%H%M}.md"
    lines = [f"# Naive baseline answers ({datetime.now():%Y-%m-%d %H:%M})\n",
             f"Chunk size {CHUNK_SIZE}, overlap {CHUNK_OVERLAP}, top-k {TOP_K}, "
             f"models {EMBED_MODEL} / {CHAT_MODEL}\n"]
    for n, q in enumerate(questions, 1):
        print(f"[{n}/{len(questions)}] {q}")
        reply, sources = answer(q, store)
        lines += [f"\n## {n}. {q}\n", reply, f"\n*Retrieved:* {', '.join(sources)}\n",
                  "\n**Correct? (yes / partly / no):**  \n**What went wrong:**  \n"]
    out.write_text("\n".join(lines))
    print(f"\nSaved to {out}. Mark each answer right or wrong; those notes drive Phase 2.")


def main():
    p = argparse.ArgumentParser(description="Naive RAG baseline")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inspect", help="show chunks, no API calls")
    s.add_argument("--show", type=int, nargs="*", default=[0, 1, 2])
    sub.add_parser("ingest", help="embed chunks into ChromaDB")
    s = sub.add_parser("ask", help="ask one question")
    s.add_argument("question")
    sub.add_parser("ask-all", help="run all questions in questions.txt")
    args = p.parse_args()
    {"inspect": cmd_inspect, "ingest": cmd_ingest, "ask": cmd_ask, "ask-all": cmd_ask_all}[args.cmd](args)


if __name__ == "__main__":
    main()
