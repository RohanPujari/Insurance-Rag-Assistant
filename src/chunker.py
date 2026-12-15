"""Phase 2, step 3: clause-based chunking with metadata tags.

Instead of cutting every 1,000 characters, we cut at the policy's own headings:

    SECTION I – PROPERTY            (section)
      B. Exclusions                 (capital-letter heading)
        1. We will not pay ...      (numbered paragraph)
          g. Water                  (lettered clause)  <- usually one chunk

Each chunk keeps its full heading path, so a chunk always knows where it sits,
and gets tags: form number, edition, document type (rulebook or endorsement).

Run on its own to see the result:
    python src/chunker.py              # stats per document
    python src/chunker.py spoilage     # print chunks containing a word
"""

import re
import sys
from pathlib import Path

from parse_pdf import parse_pdf

# ---------------------------------------------------------------------------
# Document catalog: what each PDF is. In production this would come from a
# forms database; here we write it by hand.
# ---------------------------------------------------------------------------
CATALOG = {
    "FBBP00030925.pdf": {
        "form_number": "BP 00 03", "edition": "09 25", "edition_date": "2025-09-01",
        "doc_type": "rulebook", "title": "Businessowners Coverage Form",
        "modifies": "",
    },
    "FBBP00030713_0318.pdf": {
        "form_number": "BP 00 03", "edition": "07 13", "edition_date": "2013-07-01",
        "doc_type": "rulebook", "title": "Businessowners Coverage Form",
        "modifies": "",
    },
    "BP07780713.pdf": {
        "form_number": "BP 07 78", "edition": "07 13", "edition_date": "2013-07-01",
        "doc_type": "endorsement", "title": "Restaurants",
        "modifies": "BP 00 03",
    },
    "BP07790713.pdf": {
        "form_number": "BP 07 79", "edition": "07 13", "edition_date": "2013-07-01",
        "doc_type": "endorsement",
        "title": "Restaurants - Loss Or Damage To Customers' Autos",
        "modifies": "BP 00 03",
    },
    # The CGL form (CG 00 01) is left out on purpose: it is a separate policy a
    # BOP restaurant would not hold, and its scanned text has letter errors.
}

MAX_CHARS = 2500   # a clause longer than this is split at its (1), (2) ... items

SECTION = re.compile(r"^SECTION [IVX]+\b")
CAPITAL = re.compile(r"^[A-Z]\.\s")
NUMBERED = re.compile(r"^\d{1,2}\.\s")
LETTERED = re.compile(r'^[a-z]{1,2}\.\s+["A-Z]')
ITEM = re.compile(r"^\(\d{1,2}\)\s")


def next_letter(label):
    """a -> b, z -> aa, aa -> bb (the ISO forms' lettering scheme)."""
    if not label:
        return "a"
    c = label[0]
    nxt = "a" if c == "z" else chr(ord(c) + 1)
    return nxt * (len(label) + (1 if c == "z" else 0))


def heading_level(line, last_letter):
    """Return the heading level of a line, or None for body text.
    A lettered heading only counts if it is 'a' or the next letter after the
    previous one, so Roman numerals like 'ii.' are not mistaken for headings."""
    if SECTION.match(line):
        return 0
    if CAPITAL.match(line):
        return 1
    if NUMBERED.match(line):
        return 2
    if LETTERED.match(line):
        label = line.split(".")[0]
        if label == "a" or label == next_letter(last_letter):
            return 3
    return None


def short_title(line, words=12):
    """'B. Exclusions' stays as is; a long sentence is cut to its first words."""
    w = line.split()
    return " ".join(w[:words]) + (" ..." if len(w) > words else "")


def split_long(text, limit=MAX_CHARS):
    """Split an oversized clause at its numbered items, keeping the first line."""
    lines = text.split("\n")
    head, pieces, cur = lines[0], [], []
    for ln in lines[1:]:
        if ITEM.match(ln) and sum(len(x) for x in cur) > limit * 0.6:
            pieces.append(cur)
            cur = []
        cur.append(ln)
    pieces.append(cur)
    return [head + "\n" + "\n".join(p) if i else head + "\n" + "\n".join(p)
            for i, p in enumerate(pieces) if p]


def chunk_document(pdf_path, merge_definitions=False):
    """merge_definitions=True keeps a definition's lettered parts
    ("a. Means:", "b. Includes:") in one chunk instead of splitting them."""
    meta = CATALOG[Path(pdf_path).name]
    lines = []                                  # (page, line)
    for p in parse_pdf(pdf_path):
        lines += [(p["page"], ln) for ln in p["text"].split("\n") if ln.strip()]

    path = ["", "", "", ""]                     # one slot per heading level
    raw, cur, cur_page, cur_path = [], [], None, None
    last_page = [None]                          # page of the last line added (end of chunk)
    last_letter = ""                            # last lettered heading seen (a, b, ...)

    def flush():
        if cur:
            raw.append({"page": cur_page, "page_end": last_page[0],
                        "path": [x for x in cur_path if x], "text": "\n".join(cur)})

    for page, ln in lines:
        lvl = heading_level(ln, last_letter)
        if lvl == 3 and merge_definitions and "Definitions" in path[1]:
            lvl = None                          # stay inside the definition's chunk
        if lvl is not None:
            # a new parent heading restarts the lettering; a letter moves it on
            last_letter = ln.split(".")[0] if lvl == 3 else ""
            flush()
            path[lvl] = short_title(ln)
            for deeper in range(lvl + 1, 4):
                path[deeper] = ""
            cur, cur_page, cur_path = [ln], page, list(path)
        else:
            if not cur:
                cur_page, cur_path = page, list(path)
            cur.append(ln)
        last_page[0] = page
    flush()

    chunks = []
    for r in raw:
        body = r["text"]
        # A bare heading like "B. Exclusions" is not worth a chunk on its own:
        # its title already lives in the path of the chunks below it.
        if len(body) < 120 and "\n" not in body:
            continue
        for n, piece in enumerate(split_long(body) if len(body) > MAX_CHARS else [body]):
            section_path = " > ".join(r["path"])
            label = (f"{meta['form_number']} {meta['edition']} {meta['title']} "
                     f"({meta['doc_type']}"
                     + (f", modifies {meta['modifies']}" if meta["modifies"] else "") + ")")
            chunks.append({
                # The header line is embedded with the text, so search "knows"
                # which form, edition and clause a chunk belongs to.
                "text": f"[{label}]\n[{section_path}]\n{piece}",
                "metadata": {
                    "source": Path(pdf_path).name,
                    "clause_index": len(chunks),   # order inside the document (0 = first)
                    "page": r["page"],
                    "page_end": r["page_end"],       # a clause can run onto the next page
                    "section_path": section_path,
                    "part": n + 1,
                    **meta,
                },
            })
    return chunks


def chunk_all(pdf_dir, merge_definitions=False):
    out = []
    for name in CATALOG:
        f = Path(pdf_dir) / name
        if f.exists():
            out += chunk_document(f, merge_definitions)
        else:
            print(f"Missing {name}, skipped")
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    chunks = chunk_all(root)
    if len(sys.argv) > 1:
        word = sys.argv[1].lower()
        for c in chunks:
            if word in c["text"].lower():
                print(f"\n=== {c['metadata']['source']} p.{c['metadata']['page']} "
                      f"| {len(c['text'])} chars")
                print(c["text"])
    else:
        from collections import Counter
        by_doc = Counter(c["metadata"]["source"] for c in chunks)
        sizes = sorted(len(c["text"]) for c in chunks)
        for doc, n in by_doc.items():
            print(f"{doc:28s} {n:4d} chunks")
        print(f"\nTotal {len(chunks)} chunks; size min {sizes[0]}, "
              f"median {sizes[len(sizes)//2]}, max {sizes[-1]} chars")
