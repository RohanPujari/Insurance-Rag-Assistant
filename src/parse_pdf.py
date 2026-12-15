"""Phase 2, step 1: column-aware PDF parsing with footer removal.

The ISO policy forms are printed in two columns. Plain text extraction reads
across both columns, so clauses from the left and right columns get mixed up.
Here we read PyMuPDF text blocks, put them in reading order (left column top to
bottom, then right column), and drop page footers and copyright lines.

Run on its own to check the output:
    python src/parse_pdf.py FBBP00030925.pdf 17
"""

import re
import sys
from pathlib import Path

import pymupdf

FOOTER_Y = 740          # anything starting below this line (on a 792pt page) is footer
COLUMN_GAP = 10         # tolerance around the page middle, in points

# Lines that repeat on every page and carry no policy meaning
NOISE = [
    re.compile(r"©\s*Insurance Services Office, Inc\.?,?\s*\d{4}", re.I),
    re.compile(r"\bPage \d+ of \d+\b", re.I),
    re.compile(r"^\s*(BP|CG|FBBP)\s?\d{2}\s?\d{2}\s?\d{2}\s?\d{2}\s*$"),   # bare form number line
    re.compile(r"^\s*BUSINESSOWNERS\s*$"),
    re.compile(r"THIS ENDORSEMENT CHANGES THE POLICY\.\s*PLEASE READ IT CAREFULLY\.", re.I),
]


LETTERED_HEADING = re.compile(r"^[a-z]{1,2}\.\s")
HEADING_IN_BLOCK = re.compile(r"^([a-z]{1,2}|[A-Z])\.\s+[A-Z]")


def clean_block(text):
    """Join the lines of one block into normal flowing text."""
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)       # re-join hyphenated words
    lines = [ln.strip() for ln in text.splitlines() if not any(p.search(ln) for p in NOISE)]
    out = ""
    for ln in lines:
        if not ln:
            continue
        # Keep headings like "e. Spoilage Coverage" or "B. Exclusions" on their own line
        if out and HEADING_IN_BLOCK.match(ln):
            out += "\n" + ln
        else:
            out += (" " if out else "") + ln
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def order_blocks(blocks, page_width):
    """Reading order: full-width blocks split the page into bands;
    inside each band read the left column, then the right column."""
    mid = page_width / 2
    full, rest = [], []
    for b in blocks:
        (full if b[0] < mid - COLUMN_GAP and b[2] > mid + COLUMN_GAP else rest).append(b)

    ordered = []
    edges = sorted(b[1] for b in full) + [float("inf")]
    top = float("-inf")
    full_sorted = sorted(full, key=lambda b: b[1])
    for i, edge in enumerate(edges):
        band = [b for b in rest if top <= b[1] < edge]
        left = sorted((b for b in band if b[2] <= mid + COLUMN_GAP), key=lambda b: b[1])
        right = sorted((b for b in band if b[2] > mid + COLUMN_GAP), key=lambda b: b[1])
        ordered += left + right
        if i < len(full_sorted):
            ordered.append(full_sorted[i])
            top = full_sorted[i][1]
    return ordered


def parse_pdf(path):
    """Return a list of {"page": n, "text": str} in correct reading order."""
    doc = pymupdf.open(path)
    pages = []
    for n, page in enumerate(doc, start=1):
        blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[1] < FOOTER_Y]
        parts = []
        for b in order_blocks(blocks, page.rect.width):
            t = clean_block(b[4])
            if not t:
                continue
            # A block that starts in lowercase continues the previous sentence,
            # unless it is a lettered heading like "a. Ordinance Or Law"
            if parts and t[0].islower() and not LETTERED_HEADING.match(t):
                parts[-1] += " " + t
            else:
                parts.append(t)
        pages.append({"page": n, "text": "\n".join(parts)})
    return pages


if __name__ == "__main__":
    pdf = Path(sys.argv[1])
    want = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    for p in parse_pdf(pdf):
        if p["page"] == want:
            print(p["text"])
