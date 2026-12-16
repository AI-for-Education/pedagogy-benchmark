# Multilingual Pedagogy Benchmark — Core300 V2

This branch develops the versioned multilingual CDPK Core300 pipeline. V2 uses 300 scored items
and 21 fixed few-shot examples, supports both human-reviewed and machine-translated language
releases, and is being migrated to the shared Fab Bench runner before new model evaluations.

The previous Gemini 2.5 Full899 leaderboard is V1 and is archived. Its translations and scores
must not be mixed with V2 results. See [`docs/benchmark-versions.md`](docs/benchmark-versions.md).

## Start here

- [`docs/repository-layout.md`](docs/repository-layout.md): canonical, generated, archived and
  local-only files.
- [`configs/releases/core300-human-reviewed-v1.yaml`](configs/releases/core300-human-reviewed-v1.yaml):
  active human-reviewed release manifest.
- [`scripts/README.md`](scripts/README.md): translation and dataset-preparation reference.
- [`archive/README.md`](archive/README.md): retired V1 and translation-experiment boundary.

## Setup

Requires Python ≥ 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/AI-for-Education/pedagogy-benchmark
cd pedagogy-benchmark
git switch multilingual-core300-v2
git submodule update --init   # fab-benchmarks-configs: model list, metadata and providers
uv sync                       # installs the versions pinned in uv.lock
uv run dvc pull               # datasets referenced by this revision
```

`fabdata-llm` (the library that calls the models) comes from its `dev` branch, at the commit pinned
in `uv.lock`, so `uv sync` gives everyone the same version. If you need a newer `fabdata-llm` (e.g. a
new model fails to be called), run `uv sync --upgrade-package fabdata-llm`, test it, and commit
`pyproject.toml` and `uv.lock` together.

### API keys

Copy [`.env.example`](.env.example) to `.env` (same folder) and fill in the keys of the providers you
use; leave the others empty. `.env` is ignored by git, never commit real keys.


Validate the active human-reviewed release after pulling its DVC files:

```bash
uv run python scripts/validate_core300_release.py
uv run pytest -q
```

Build and check its native Fab Bench inputs:

```bash
uv run python scripts/build_fab_bench_inputs.py \
  --release configs/releases/core300-human-reviewed-v1.yaml
uv run fab-bench check-inputs \
  build/fab-bench/core300-human-reviewed-v1/inputs.jsonl
```

After Fab Bench has run the configured models, score the experiment with the benchmark's existing
A–G answer parser:

```bash
uv run python scripts/score_fab_bench_results.py \
  build/fab-bench/core300-human-reviewed-v1/experiment \
  --release configs/releases/core300-human-reviewed-v1.yaml
```

This writes item-, language-, and category-level CSVs under
`build/fab-bench/core300-human-reviewed-v1/scores/`. Missing calls, API errors, and unparseable
answers are reported separately and remain in the fixed 300-item denominator rather than being
silently dropped.

The adapter reads the release manifest rather than branching on provenance. Human-reviewed and
machine-translated releases therefore use the same prompt and input-generation code. Every call ID
includes the immutable release version, language code and English-derived question ID so responses
cannot be reused across translation versions by accident.

## Machine-translation pipeline

V2 uses the direct Gemini SDK for translation and Fab Bench for evaluation. The two stages meet at
the immutable release manifest; FDLLM is not used to generate translations.

Build the exact 321-row English package shared by every translated language:

```bash
uv run python scripts/build_core300_translation_source.py
```

For a local two-item translation smoke test:

```bash
uv run python scripts/translate_cdpk_gemini.py \
  --languages Hausa \
  --language-code ha \
  --output-slug ha \
  --model EXACT_GEMINI_MODEL_ID \
  --env-file .env \
  --limit 2
```

The production runner accepts local paths or `gs://` URIs, uploads a checkpoint after each completed
question, and resumes from the GCS checkpoint. Cloud Run packaging and deployment instructions are
in [`deploy/cloudrun/translation/README.md`](deploy/cloudrun/translation/README.md).

After a complete translation, `scripts/prepare_core300_machine_release.py` verifies the source and
output hashes, splits the 21 development examples from the 300 scored items, records provenance,
and adds the language to a draft machine-translated release. That release is then passed unchanged
to `build_fab_bench_inputs.py` and `score_fab_bench_results.py`.

## Repository layout

```
├── archive/                 # documentation for retired versions/experiments
├── build/                   # reproducible local builds; ignored
├── configs/releases/        # active immutable release manifests
├── deploy/cloudrun/         # translation container and Cloud Run Job deployment
├── configs/models/          # model panels and historical experiment panels
├── docs/                    # version and repository-boundary documentation
├── data/
│   ├── final/                 # canonical versioned release data (DVC) + provenance (Git)
│   ├── translation_log.json  # historical and current machine-translation provenance
│   ├── cache/                # archived/shared legacy response cache (DVC)
│   └── results/              # generated local results; ignored
├── fab-benchmarks-configs/  # submodule: custom_models.yaml, models.csv, providers.csv
├── scripts/                 # source, translation, release, evaluation and analysis tools
├── src/cdpk/                # release contracts, cloud helpers, prompts and scoring
└── tests/                   # release and preparation integrity tests
```

## Active language releases

`core300-human-reviewed-v1` currently contains Krio (`kri`) and Tanzanian Kiswahili (`swa-tz`).
Additional reviewed languages are added through the same validated release manifest. A separate
machine-translated V2 release will be created only after its translation model and immutable
version are selected.

English Core300 is the evaluation reference but is not published as a configuration of the
human-reviewed translation dataset. All language files retain the English `question_id` values so
they can be aligned with that reference.

## Other documentation

| File | What |
|---|---|
| [`scripts/README.md`](scripts/README.md) | translation and dataset preparation reference |
| [`docs/benchmark-versions.md`](docs/benchmark-versions.md) | V1 archive and V2 contract |
| [`docs/repository-layout.md`](docs/repository-layout.md) | storage and generation boundaries |
| [`fab-benchmarks-configs/README.md`](fab-benchmarks-configs/README.md) | adding a new model: `custom_models.yaml`, `models.csv`, providers, deploying models, checking the leaderboard upload |
| [`RERUN_FEATURE_PLAN.md`](RERUN_FEATURE_PLAN.md) | plan, not implemented: a `--rerun` option that retries only the failed API calls |
| [`llm-hardware-tier-methodology.md`](llm-hardware-tier-methodology.md) | how models are mapped to hardware tiers in `create_multilingual_comparison_plots.py` |

## About the original benchmark

The benchmark comes from the paper
[Benchmarking the Pedagogical Knowledge of Large Language Models](https://arxiv.org/abs/2506.18710):
1,143 questions from teacher qualification exams, split into the **CDPK** benchmark (920 questions,
cross-domain pedagogical knowledge) and the **SEND** benchmark (223 questions, special educational
needs and disabilities). The English questions are on
[Hugging Face](https://huggingface.co/datasets/AI-for-Education/pedagogy-benchmark).

> The documentation of the original English benchmark (single-language runner
> `scripts/run_pedagogy_benchmark.py`, model configuration with fabdata-llm, results layout) is
> **not relevant for this branch** and has been removed from this README. See the `main` branch for
> it. On this branch, use the pipeline described in [`scripts/README.md`](scripts/README.md).


## License

[MIT](LICENSE)
