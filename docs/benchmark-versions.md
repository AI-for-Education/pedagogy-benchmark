# Multilingual benchmark versions

## V1 — archived Gemini 2.5 Full899 benchmark

- Status: archived; no new leaderboard runs.
- Translation basis: the existing Gemini 2.5 translations and historical language releases.
- Scored set: Full899 (the 920 CDPK questions minus 21 few-shot examples).
- Source boundary: `multilingual_base` at commit `8c3e8c8`, plus the DVC objects referenced there.
- Policy: preserve published results and translation provenance; do not reinterpret them as V2 or
  replace their translations underneath the archived leaderboard.

V1 is intentionally not being exhaustively converted into native Fab Bench results because it is
retired rather than carried forward. Any retained results are historical evidence, not reusable
V2 calls.

## V2 — active Core300 benchmark

- Status: in development.
- Scored set: 300 frozen Core300 questions.
- Few-shot set: 21 fixed development examples, three per category and never scored.
- Human-reviewed release: `core300-human-reviewed-v1` (currently Krio and Tanzanian Kiswahili).
- Machine-translated release: to be versioned after the successor translation model is selected.
- Evaluation path: native Fab Bench, with stable item IDs, pinned model configuration, resumable
  calls and scoring by item ID.

Each published translation/review release is immutable. A translator or review change creates a
new benchmark version and requires all affected languages to be evaluated again.
