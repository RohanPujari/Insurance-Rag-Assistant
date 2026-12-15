# Phase 2 review (run 2026-12-11 18:12)

Score: 3 correct, 3 partly, 4 wrong (baseline: 1 correct, 4 partly, 5 wrong).
Retrieval: the right clause was found for every question that has an answer in the documents.

| # | Question | Baseline | Phase 2 | Note |
| --- | --- | --- | --- | --- |
| 1 | Freezer spoilage | Partly | Partly (better) | Now includes the maintenance-agreement rule; still leaves out the exclusions list and deductible |
| 2 | Food contamination | Wrong | **Correct** | $10,000 limit, separate $3,000 advertising limit, no fines |
| 3 | Valet dents car | Partly | Partly | Still misses: only applies if the Declarations show this coverage. Needs customer data |
| 4 | Lock replacement | Partly | **Correct** | $1,000 limit and $100 deductible |
| 5 | "Your product" | Correct | Partly | Definition split into "a. Means" and "b. Includes" chunks; answer used only part a |
| 6 | Sewer backup | Wrong | **Correct** | Excluded under g. Water (3) |
| 7 | Property deductible | Partly | Wrong | Right chunk found ("Deductible shown in the Declarations") but model said "not found" because it expected a number. Prompt too strict; needs customer data |
| 8 | Spoilage change between editions | Wrong | Wrong | Spoilage is only in the BP 07 78 endorsement, not in either rulebook. Needs edition-aware comparison |
| 9 | Liquor liability | Wrong | Wrong | Right chunk found in full, including "applies only if you are in the business of serving alcohol". Model did not apply it, because it was not told the customer is a restaurant. Needs customer context |
| 10 | Claim payout | Wrong | Wrong | Answered instead of handing off. Needs the intent router |

## What this tells us

- Parsing and chunking fixed retrieval: 2, 4, 6 are now correct, and 1, 9 now get the complete clause.
- The remaining failures are not search problems:
  - Answer step too strict or missing context: 7, 9 (prompt + customer profile)
  - Customer data needed: 3, 7
  - Version comparison: 8
  - Decision questions: 10 (router + handoff)
- Small chunking fix: keep a definition's "a. Means" and "b. Includes" parts in one chunk (5).
