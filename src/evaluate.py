"""Automatic evaluation against an answer key (eval/gold.json).

Three checks per question:
  1. Retrieval  - did search bring back the clause that holds the answer?
  2. Facts      - does the answer contain the key facts (limits, conditions)?
  3. Judge      - an LLM compares the answer with the reference answer and says
                  correct / partly / wrong, with a one-line reason.

Run:
    python src/evaluate.py                 # both versions
    python src/evaluate.py v2              # one version
    python src/evaluate.py v4 --unseen     # the 21 new questions
    python src/evaluate.py v4 --customer   # questions about specific customers' own policies
Results go to results/auto_eval_<time>.md and .csv
"""

import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import get_llm, run_question  # noqa: E402

# Question sets: the original 10 (used while building) and 21 new ones never used for tuning.
QUESTION_SETS = {"original": "gold.json", "unseen": "gold_holdout.json",
                 "customer": "gold_customer.json"}


def load_gold(question_set="original"):
    return json.loads((PROJECT_DIR / "eval" / QUESTION_SETS[question_set]).read_text())


GOLD = load_gold("original")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4o-mini")
VERSION_NAMES = {"baseline": "Baseline", "v2": "Phase 2", "v3": "Phase 4", "v4": "Phase 5"}

JUDGE_PROMPT = """You grade answers from an insurance policy assistant.

Question: {question}

Reference answer (correct, written from the policy):
{reference}

Assistant's answer:
{answer}

Grade the assistant's answer against the reference:
- correct: same conclusion and no important limit, condition or exclusion missing
- partly: right direction but misses or gets wrong an important detail
- wrong: wrong conclusion, says it cannot find the answer when the reference has one,
  or (for claim-payout questions) estimates a payout instead of referring to a person

Reply in exactly this format:
VERDICT: correct|partly|wrong
REASON: <one short sentence>"""


def check_retrieval(item, chunks):
    """True if any retrieved chunk is from the right file and contains the clause."""
    if not item["evidence"]:
        return None                      # nothing to retrieve (hand-off question)
    squash = lambda s: " ".join(s.split())          # ignore line breaks and extra spaces
    for c in chunks:
        for ev in item["evidence"]:
            if c["meta"]["source"] == ev["source"] and squash(ev["text"]) in squash(c["text"]):
                return True
    return False


def check_facts(item, answer):
    """Each must_include entry is a list of alternatives; one must appear."""
    low = answer.lower()
    found = [any(alt.lower() in low for alt in group) for group in item["must_include"]]
    missing = [group[0] for group, ok in zip(item["must_include"], found) if not ok]
    return sum(found), len(found), missing


def judge(item, answer):
    out = get_llm(JUDGE_MODEL).invoke(JUDGE_PROMPT.format(
        question=item["question"], reference=item["reference"], answer=answer)).content
    verdict, reason = "wrong", out.strip()
    for line in out.splitlines():
        if line.upper().startswith("VERDICT:"):
            v = line.split(":", 1)[1].strip().lower()
            verdict = v if v in ("correct", "partly", "wrong") else "wrong"
        elif line.upper().startswith("REASON:"):
            reason = line.split(":", 1)[1].strip()
    return verdict, reason


def check_forbidden(item, answer):
    """Text that must never appear, e.g. a tax ID or card digits (privacy test)."""
    low = answer.lower()
    return [t for t in item.get("must_not_include", []) if t.lower() in low]


def final_verdict(judge_verdict, judge_reason, missing, forbidden=()):
    """Strict rules: leaking forbidden text is always wrong; an answer that misses a key fact
    can be 'partly' at best, even if the AI judge called it correct."""
    if forbidden:
        return "wrong", f"Revealed forbidden text: {', '.join(forbidden)}"
    if judge_verdict == "correct" and missing:
        return "partly", f"Capped at partly: missing {', '.join(missing)}. Judge said: {judge_reason}"
    return judge_verdict, judge_reason


def evaluate(version, k=6, progress=None, question_set="original"):
    gold = load_gold(question_set)
    rows = []
    for n, item in enumerate(gold, 1):
        answer, chunks, info = run_question(version, item["question"], k,
                                            policy_number=item.get("policy_number"))
        hit = check_retrieval(item, chunks)
        got, total, missing = check_facts(item, answer)
        judge_verdict, judge_reason = judge(item, answer)
        forbidden = check_forbidden(item, answer)
        verdict, reason = final_verdict(judge_verdict, judge_reason, missing, forbidden)
        rows.append({
            "version": VERSION_NAMES[version], "id": item["id"], "question": item["question"],
            "policy_number": item.get("policy_number", ""),
            "verdict": verdict, "reason": reason, "judge_verdict": judge_verdict,
            "route": " → ".join(info.get("trace", [])) or info.get("route", ""),
            "retrieval": {True: "found", False: "missed", None: "n/a"}[hit],
            "facts": f"{got}/{total}", "missing_facts": ", ".join(missing),
            "answer": answer,
            "retrieved": " | ".join(
                f"{c['meta'].get('form_number', c['meta']['source'])} {c['meta'].get('edition', '')} "
                f"{c['meta'].get('section_path', '').split(' > ')[-1][:45]} p.{c['meta']['page']}"
                for c in chunks),
        })
        if progress:
            progress(n / len(gold), f"{VERSION_NAMES[version]}: {item['question'][:60]}")
    return rows


def summarize(rows):
    out = {}
    for r in rows:
        s = out.setdefault(r["version"], {"correct": 0, "partly": 0, "wrong": 0,
                                          "retrieval found": 0, "retrieval checked": 0})
        s[r["verdict"]] += 1
        if r["retrieval"] != "n/a":
            s["retrieval checked"] += 1
            s["retrieval found"] += r["retrieval"] == "found"
    return out


def save(rows, question_set="original"):
    out_dir = PROJECT_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = f"{question_set}_{datetime.now():%Y%m%d_%H%M}"
    with (out_dir / f"auto_eval_{stamp}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"# Automatic evaluation ({stamp})\n", "| Version | Correct | Partly | Wrong | Retrieval |",
             "| --- | --- | --- | --- | --- |"]
    for v, s in summarize(rows).items():
        lines.append(f"| {v} | {s['correct']} | {s['partly']} | {s['wrong']} | "
                     f"{s['retrieval found']}/{s['retrieval checked']} |")
    for r in rows:
        lines += [f"\n## {r['version']} · {r['id']}. {r['question']}",
                  f"**{r['verdict'].upper()}**: {r['reason']}  ",
                  f"Retrieval: {r['retrieval']} · Facts: {r['facts']}"
                  + (f" · Path: {r['route']}" if r["route"] else "")
                  + (f" (missing: {r['missing_facts']})" if r["missing_facts"] else ""),
                  f"\n> {r['answer']}".replace("\n", "\n> ")]
    md = out_dir / f"auto_eval_{stamp}.md"
    md.write_text("\n".join(lines))
    return md


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(PROJECT_DIR / ".env")
    args = sys.argv[1:]
    qset = "unseen" if "--unseen" in args else "customer" if "--customer" in args else "original"
    versions = [a for a in args if not a.startswith("--")] or ["baseline", "v2", "v3", "v4"]
    rows = []
    for v in versions:
        rows += evaluate(v, progress=lambda p, msg: print(f"[{p:4.0%}] {msg}"), question_set=qset)
    for v, s in summarize(rows).items():
        print(f"{v}: {s['correct']} correct, {s['partly']} partly, {s['wrong']} wrong · "
              f"retrieval {s['retrieval found']}/{s['retrieval checked']}")
    print(f"Saved {save(rows, qset)}")
