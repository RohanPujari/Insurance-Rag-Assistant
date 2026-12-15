# Baseline review: naive RAG (run 2026-12-09 23:11)

Checked against the PDF text. Score: 1 correct, 4 partly, 5 wrong.

| # | Question | Verdict | What the policy actually says | Why naive RAG failed |
| --- | --- | --- | --- | --- |
| 1 | Freezer breakdown spoilage | Partly | Covered (BP 07 78 e.), $10,000 limit. Missed: 10 exclusions (e.g. water, power disconnected by a switch), deductible from Declarations, and you must keep a refrigeration maintenance agreement or coverage is suspended | Clause spans 2 pages; conditions sat in chunks the answer ignored |
| 2 | Food contamination shutdown | Wrong on limit | $10,000 for items (a)-(d); advertising (e) capped separately at $3,000; fines and penalties not paid | Sub-limit and exclusion in a neighbouring chunk; model merged limits |
| 3 | Valet dents customer's car | Partly | BP 07 79 covers it only if the Declarations show a limit and premium for Customers' Autos; collision deductible applies; theft by insured excluded | Cannot check the customer's declarations; condition on p.1 dropped |
| 4 | Lock replacement | Partly | Covered, max $1,000 per occurrence, $100 deductible | Limit and deductible missing from answer |
| 5 | "Your product" definition | Correct | Section II definition | Answered from the 2025 edition without knowing which edition the customer has |
| 6 | Sewer backup in kitchen | Wrong | Excluded: water exclusion B.1.g(3), water that backs up from a sewer or drain (unless a water back-up endorsement is added) | Two-column extraction put items (2)-(3) under the "e. Utility Services" heading; heading "g. Water" is 100 lines away |
| 7 | Property deductible | Partly | "Amount shown in the Declarations" is correct, but no number | Needs the customer's policy data (database), not the rulebook |
| 8 | Spoilage change between editions | Wrong / unhelpful | Spoilage is not in either base form at all; it comes from the BP 07 78 endorsement, which is the same for both | No edition metadata; cannot compare versions or explain where coverage lives |
| 9 | Liquor liability, drunk customer crash | Wrong | Excluded (Section II exclusion c.) because a restaurant is in the business of serving alcohol; needs a liquor liability endorsement | The sentence "applies only if you are in the business of ... serving ..." is split across a page break and interleaved with another exclusion |
| 10 | How much will my claim pay | Wrong behaviour | Should hand off to a licensed person | No intent router; said "not found" instead of routing |

## Fixes for Phase 2 (mapped to failures)

| Failure | Questions | Fix |
| --- | --- | --- |
| Two-column text read in the wrong order | 6, 9 | Column-aware PDF parsing (pymupdf blocks or pdfplumber by column) |
| Clauses split, conditions and sub-limits lost | 1, 2, 4 | Structure-aware chunking: one chunk per lettered coverage or exclusion, with its limits and exceptions |
| Page footers in text | all | Strip footer and copyright lines before chunking |
| No edition or document-type tags | 5, 8 | Metadata: form_number, edition, doc_type (base form / endorsement), section path |
| Needs customer data | 3, 7 | Database tool for declarations (Phase after RAG) |
| Decision questions answered or dropped | 10 | Intent router with licensed-agent handoff |
