# Historical benchmark material

This directory documents retired experiments and benchmark versions. It does not contain copies
of large datasets or model outputs; those remain in Git/DVC history to avoid duplication.

## V1 multilingual benchmark

The retired Gemini 2.5 Full899 benchmark is preserved by the `multilingual_base` branch at commit
`8c3e8c8` and the DVC pointers at that revision. The active Core300 V2 pipeline must not read V1
translations or caches by default.

## 2026 translation-model experiment

The Argon-versus-original investigation is retained as research evidence. Its model panels remain
under `configs/models/translation_experiment_mo_*.yaml`; analysis and supervision scripts remain
under `scripts/`. Generated figures, logs and decks belong under ignored `data/results/` or
`artifacts/`, not in Git.

This archive boundary is documentary until the Fab Bench V2 migration is complete. Historical
files should not be deleted merely to make the active tree look smaller.
