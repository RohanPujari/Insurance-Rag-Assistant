"""Shared question-answering code used by the app and the evaluator."""

from functools import lru_cache

import naive_rag
import rag_v2
import rag_v3

MODULES = {"baseline": naive_rag, "v2": rag_v2, "v3": rag_v3}


@lru_cache(maxsize=None)
def get_store(version):
    return MODULES[version].get_store()


@lru_cache(maxsize=None)
def get_llm(model):
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model, temperature=0)


def _chunks(hits):
    return [{"text": d.page_content, "meta": d.metadata, "distance": round(s, 3)} for d, s in hits]


def run_question(version, question, k=6, policy_number=None):
    """Answer a question with one version.
    Returns (answer, chunks, info). info holds the path taken for the LangGraph version."""
    if version == "v4":
        import graph_rag
        final = graph_rag.run(question, policy_number)
        info = {"route": final.get("route", ""), "trace": final.get("trace", []),
                "handoff_ticket": final.get("handoff_ticket")}
        return final["answer"], _chunks(final.get("hits", [])), info

    store = get_store(version)
    if version == "v3":
        hits = rag_v3.retrieve(question, store)
        prompt, model = rag_v3.build_prompt(question, hits), rag_v3.CHAT_MODEL
    else:
        hits = store.similarity_search_with_score(question, k=k)
        if version == "baseline":
            context = "\n\n".join(f"[{d.metadata['source']} p.{d.metadata['page']}]\n{d.page_content}"
                                  for d, _ in hits)
            prompt, model = naive_rag.PROMPT, naive_rag.CHAT_MODEL
        else:
            context = "\n\n---\n\n".join(f"{d.page_content}\n(page {d.metadata['page']})"
                                         for d, _ in hits)
            prompt, model = rag_v2.PROMPT, rag_v2.CHAT_MODEL
        prompt = prompt.format(context=context, question=question)
    return get_llm(model).invoke(prompt).content, _chunks(hits), {}
