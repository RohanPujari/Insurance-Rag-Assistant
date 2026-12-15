"""Which vector collection is live, and how to open any collection.

The ingestion service builds a NEW collection (e.g. policies_20270105_0930) in the background.
Only after it passes validation does it write its name to data/active_index.json.
The query service reads that file on every request, so it switches to the new index
without restarting, and switching back (rollback) is just writing the old name again.
"""

import json
import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DB_DIR = PROJECT_DIR / "chroma_db"
POINTER = PROJECT_DIR / "data" / "active_index.json"
DEFAULT_COLLECTION = "clause_v3"          # used until the ingestion service activates another
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")


def active_collection():
    try:
        return json.loads(POINTER.read_text())["collection"]
    except (FileNotFoundError, KeyError, ValueError):
        return DEFAULT_COLLECTION


def set_active(name, note=""):
    POINTER.parent.mkdir(exist_ok=True)
    tmp = POINTER.with_suffix(".tmp")
    tmp.write_text(json.dumps({"collection": name, "activated_at": datetime.now().isoformat(
        timespec="seconds"), "note": note}, indent=2))
    tmp.replace(POINTER)                   # atomic swap: readers never see a half-written file


def embeddings():
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=EMBED_MODEL)


def client():
    import chromadb
    return chromadb.PersistentClient(path=str(DB_DIR))


def list_collections():
    return sorted(c if isinstance(c, str) else c.name for c in client().list_collections())


@lru_cache(maxsize=8)
def store_for(name):
    from langchain_chroma import Chroma
    return Chroma(collection_name=name, embedding_function=embeddings(),
                  persist_directory=str(DB_DIR))


def active_store():
    return store_for(active_collection())
