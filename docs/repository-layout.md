# Repository layout

This branch develops the multilingual CDPK Core300 V2 pipeline. Files are separated by whether
they are canonical inputs, reproducible builds, historical evidence, or local analysis artifacts.

## Canonical and tracked

- `configs/releases/`: immutable benchmark release manifests and active-language declarations.
- `data/final/`: canonical release CSVs and internal provenance. Dataset CSVs are stored with DVC;
  provenance JSON is stored in Git.
- `scripts/prepare_cdpk_core300_reviewed.py`: validates review-platform exports and creates the
  canonical, legacy-runner compatibility, and public Hugging Face outputs.
- `src/`: benchmark and prompt implementation.
- `tests/`: integrity and pipeline tests.

## Generated and ignored

- `build/huggingface/`: sanitized public upload bundles regenerated from canonical release data.
- `data/*Core300*_ep/`: category splits used temporarily by the legacy runner.
- `data/*_argon4low_ep/`: category splits from the 2026 translation-model experiment.
- `data/results/`, `data/cache_local/`: local results and response caches.
- `artifacts/`: reports, decks, screenshots and reviewer-analysis exports. This directory may
  contain internal reviewer comments and must not be published.

## Historical

The Gemini 2.5 Full899 multilingual benchmark is V1. It remains reproducible from the
`multilingual_base` branch at commit `8c3e8c8` and its DVC pointers. V2 must not silently overwrite
or mix those translations and scores. See `archive/README.md`.

## Data flow

```text
review-platform export or machine translation
                  |
                  v
validated canonical language release (data/final)
                  |
                  +--> public Hugging Face build (build/huggingface)
                  |
                  +--> fab-bench inputs --> model responses --> scoring/leaderboard
```

Human-reviewed and machine-translated inputs converge at the canonical-language boundary. Model
evaluation must not have separate calling logic for the two provenance types.

For machine translation, `build_core300_translation_source.py` deterministically selects the same
21 few-shot and 300 scored English items used by evaluation. `translate_cdpk_gemini.py` translates
that package directly through the Gemini SDK and can checkpoint locally or to GCS. A completed
translation and its hashed manifest are accepted by `prepare_core300_machine_release.py`, which
creates the same canonical dev/test layout used by reviewed releases. Cloud Run configuration lives
under `deploy/cloudrun/translation/`.

`scripts/build_fab_bench_inputs.py` implements that shared boundary. It reads any valid release
manifest, selects the three target-language development examples matching each scored item's
category, and writes 300 native Fab Bench calls per language under `build/fab-bench/<release>/`.
The generated JSONL is a reproducible build artifact and is not committed.

`scripts/score_fab_bench_results.py` joins native Fab Bench responses back to the same release
manifest and uses the benchmark's existing answer parser. It emits item-, language-, and
category-level scores while retaining missing, failed, and unparseable calls in the full release
denominator. This scorer is also shared by human-reviewed and machine-translated releases.

## Review-platform source hashes

Internal provenance retains the exact byte hash of each language's supplied English source file.
Those hashes can differ because platform packages normalized embedded newlines differently. The
release validator compares the stable IDs, answer keys and semantic metadata across languages;
byte hashes are retained only to reproduce each original review input exactly.
