# Repository audit — 10 December 2026

## Outcome

The repository now has an explicit Core300 V2 boundary without deleting the retired Full899
benchmark or local research data. The active human-reviewed release is declared in
`configs/releases/core300-human-reviewed-v1.yaml` and validated independently of the legacy runner.

## Active V2 material

- `data/final/core300-human-reviewed-v1/{kri,swa-tz}/{dev,test}.csv`: canonical release data,
  represented by per-file DVC pointers.
- `data/final/core300-human-reviewed-v1/{kri,swa-tz}/provenance.json`: internal reproducibility
  records, tracked directly in Git.
- `scripts/prepare_cdpk_core300_reviewed.py`: review-platform ingestion and release builder.
- `scripts/validate_core300_release.py`: pre-publication/evaluation release gate.
- `build/huggingface/core300-human-reviewed-v1/`: reproducible and ignored publication bundle.
- `src/cdpk/language_prompts.py`: temporary legacy-runner prompt registrations for the two reviewed
  languages; these will be superseded by the Fab Bench adapter.

## Archived or historical

- V1 remains preserved on `multilingual_base` at `8c3e8c8` plus its DVC objects.
- Existing Gemini 2.5 translations, Full899 question configs and response caches were not deleted.
- The 2026 Argon translation-model experiment scripts/configs are retained for research
  reproducibility but are not part of the active V2 release.
- Previously missing Hausa/Twi translation-log history and Hausa DVC/config pointers were restored
  so the archive is not partial.

## Ignored local material

- `artifacts/`: reports, decks, screenshots and exports that can include reviewer comments.
- `build/`: publication bundles and test fixtures.
- generated Core300/Argon category splits and question YAMLs used by the legacy runner.
- `data/practice/`: translation-platform practice staging, not evaluation data.
- OS and local assistant metadata.

Ignoring these paths does not delete them. It prevents accidental publication or commits.

## Integrity checks completed

- Krio: 21 unique dev items and 300 unique test items.
- Tanzanian Kiswahili: 21 unique dev items and 300 unique test items.
- Languages have identical item ordering, answer keys and benchmark metadata.
- Dev/test IDs do not overlap.
- Required question and A–D answer text is complete.
- Public build contains no reviewer identity/comment/adjudication fields.
- Root test discovery excludes the nested model-config submodule; the root suite passes.

The English source files recorded for Krio and Kiswahili have different byte hashes because two
dev-question strings use different newline bytes. Their normalized text is equivalent. Exact hashes
remain in provenance so each review input can still be reconstructed.

## Deliberately unresolved before Fab Bench migration

1. **No paid V2 evaluation yet.** The legacy FDLLM runner must not create the first V2 production
   results.
2. **Fab Bench adapter, input builder, scorer and run configs are not implemented yet.** This is the
   next engineering phase.
3. **Model registry change is local inside the submodule.** `gemini-3.1-pro` aliases the provider's
   `models/gemini-3.1-pro-preview` API name. It must be committed upstream or replaced by a pinned
   V2 Fab Bench registry; a dirty submodule is not reproducible.
4. **New DVC objects are local.** Their pointers can be committed now, but `dvc push` is required
   before collaborators can pull the canonical reviewed CSVs.
5. **Archived DVC objects are not all present locally.** Their pointers remain valid; pull them only
   when reproducing V1 rather than making them a V2 prerequisite.

## Next phase acceptance criteria

The Fab Bench migration is ready for a production run only when:

- it creates exactly 300 stable inputs per language;
- each prompt contains the intended three category-specific few-shot examples;
- a pinned registry and explicit run configuration determine every model call;
- dry-run planning reports the exact expected call count;
- restart/resume reuses completed result IDs;
- scoring joins on stable item ID and uses all 300 items as the denominator;
- a small smoke run completes and reruns with zero duplicate calls.
