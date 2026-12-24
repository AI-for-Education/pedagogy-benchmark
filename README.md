# Multilingual Pedagogy Benchmark (branch `multilingual_base`)

This branch is used to **run and maintain the
[Fab AI Multilingual Pedagogy Benchmark](https://www.fab-ai.org/initiatives/ai-for-education/edtech-quality/benchmarks?benchmarkType=multilingual_pedagogy&benchmark=EN&modelMode=default&price=10&dataset=&models=%5B%5D)**:
the pedagogy benchmark translated into other languages (Arabic, Dari, Hausa, Kiswahili, Luganda,
Nyankore, Pashto, Yoruba, ...), run on many LLMs, and published on the fab-ai.org leaderboard.

## 👉 Start here: [`scripts/README.md`](scripts/README.md)

It explains the whole process step by step, with the commands to run: adding a language,
translating the benchmark (CDPK and SEND), preparing the
dataset, running the models, checking the runs, building the results tables and publishing the
scores to the leaderboard and, in the results schema, to GCS.

## Setup

Requires Python ≥ 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/AI-for-Education/pedagogy-benchmark
cd pedagogy-benchmark
git switch multilingual_base
uv sync                       # installs the versions pinned in uv.lock
uv run dvc pull               # datasets and cached model responses (DVC, Azure remote)
```

`custom_models.yaml`, `models.csv` and `providers.csv` are not in this repo: scripts download them
from the public bucket `gs://fab-open-configs` to the repo root when they run
([`src/cdpk/shared_configs.py`](src/cdpk/shared_configs.py)). They are maintained in the
[fab-benchmarks-configs](https://github.com/Fab-Inc/fab-benchmarks-configs) repo and published to the
bucket on each merge to its `main`. The local copies are gitignored and overwritten on each run, so
never edit them; if the bucket can't be reached, the script fails instead of using a stale copy.

`fabdata-llm` (the library that calls the models) comes from its `dev` branch, at the commit pinned
in `uv.lock`, so `uv sync` gives everyone the same version. If you need a newer `fabdata-llm` (e.g. a
new model fails to be called), run `uv sync --upgrade-package fabdata-llm`, test it, and commit
`pyproject.toml` and `uv.lock` together.

### API keys

Copy [`.env.example`](.env.example) to `.env` (same folder) and fill in the keys of the providers you
use; leave the others empty. `.env` is ignored by git, never commit real keys.


## Repository layout

```
├── configs/models/          # lists of models to run (model id: display name)
├── configs/questions/       # one question config per language and category (written by step 3)
├── data/
│   ├── pedagogy_benchmark_full_datasets/  # English source + translated datasets (DVC)
│   ├── <Language>[_ep]/                   # per-category test/dev splits (DVC)
│   ├── translation_log.json               # source version and model of every translation
│   ├── cache/, cache_local/               # cached model responses (shared via DVC / local only)
│   ├── results/                           # benchmark results and multilingual tables
│   └── web/                               # leaderboard JSON files
├── results_config.json      # results schema config: the metric and the benchmarks (one per language)
├── results/                 # results schema files, CDPK-<code>/ (gitignored, uploaded to GCS)
├── scripts/                 # pipeline scripts, see scripts/README.md
├── src/cdpk/                # benchmark code (prompts per language, runner, answer parsing, result files)
└── tests/                   # uv run pytest
```

Results are also published in the results schema v1.0 shared by every benchmark repo
([`docs/results_schema.md` in fab-benchmarks-configs](https://github.com/Fab-Inc/fab-benchmarks-configs/blob/tmp/results-schema/docs/results_schema.md)),
one benchmark per language (`CDPK-ar`, `CDPK-sw`, ...), to
`gs://fab-benchmarks-hub/benchmarks/<benchmark>/`: see
[`scripts/README.md`, step 7b](scripts/README.md#step-7b-publish-result-files-to-gcs-results-schema-v10-write_results_filespy-upload_resultspy).
English (CDPK-en) is published from `LLM_benchmark` until the two repos are merged
([`consolidation_plan.md`](consolidation_plan.md)).

## Languages

All languages are CDPK only. The leaderboard uses the `_ep` (English Prompt) variant, see
[`scripts/README.md`](scripts/README.md#step-1-register-the-language).

| Status | Folders (`data/<Slug>/`) |
|---|---|
| **On the leaderboard** (`LANG_IDS` in `scripts/format_data_web.py`) | `English`, `Arabic_ep`, `Swahili_ep`, `Hausa_ep`, `Pashto_ep`, `Yoruba_ep`, `Dari_ep`, `Luganda_ep`, `Nyankore_ep` |
| Translated, prepared and run, **not on the leaderboard** | `French_ep`, `Twi_ep`, `Xhosa_ep`, `Northern_Sotho_ep` |
| Translation-model experiment (same languages translated again with Gemini-4 Argon Low) | `Arabic_argon4low_ep`, `Hausa_argon4low_ep`, `Luganda_argon4low_ep` |
| 300-question core subset (`data/final_300_original_question_indices.csv`) | `French_Core300_ep` |
| Native-prompt variants (instructions also translated) | `Hausa`, `Swahili`, `Yoruba`, `Luganda`, `Nyankore` |
| Human-reviewed translation | `Luganda_ep_reviewed` |
| Raw translation only, not cleaned or prepared | `swahili_tz` (in `data/translation_log.json`, no entry in `language_prompts.py`) |

Which model translated each language is recorded in `data/translation_log.json`.

## Other documentation

| File | What |
|---|---|
| [`scripts/README.md`](scripts/README.md) | **the pipeline, step by step** |
| [Results schema](https://github.com/Fab-Inc/fab-benchmarks-configs/blob/tmp/results-schema/docs/results_schema.md) (fab-benchmarks-configs, branch `tmp/results-schema`) | the format of the files published to GCS (`results_config.json`, `<benchmark>_metadata.json`, `_metric_data.csv`, `_response_data.csv`) |
| [fab-benchmarks-configs README](https://github.com/Fab-Inc/fab-benchmarks-configs#adding-a-new-model) | adding a new model: `custom_models.yaml`, `models.csv`, providers, deploying models, checking the leaderboard upload |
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
