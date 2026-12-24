#!/usr/bin/env python3
"""
Write the result files of the translated CDPK benchmarks in the results schema v1.0,
one benchmark per language.

The schema is docs/results_schema.md in fab-benchmarks-configs (branch
tmp/results-schema). The benchmarks, their subsets and the accuracy metric are
defined in results_config.json at the repo root, the only hand-written input.

Output, <out-root> defaulting to the repo's results/ (gitignored; check and upload
the files with scripts/upload_results.py):

    <out-root>/CDPK-sw/
        CDPK-sw_metadata.json       the benchmark's entry in results_config.json, its
                                    metrics' definitions, the experiments in the data
        CDPK-sw_metric_data.csv     one row per (experiment, model, subset, metric):
                                    overall, then per subject, then per level
        CDPK-sw_response_data.csv   one row per (experiment, model, subset): call
                                    errors, tokens, latency
    <out-root>/CDPK-ar/
        ... the same for every language in BENCHMARKS

Run from the repo root:

    uv run python scripts/write_results_files.py                    # every language
    uv run python scripts/write_results_files.py --benchmark CDPK-sw

English is not here. CDPK-en (and SEND-en) are published from LLM_benchmark
(scripts/write_results_files.py), which runs the leaderboard's English dataset and
prompt. Merging LLM_benchmark and pedagogy-benchmark into a single repo is left for
later: see consolidation_plan.md. This script is kept as close as possible to
LLM_benchmark's (same steps, same function names, same level rules) so both can move
to one shared package later. The differences: the benchmarks are languages, the test
CSVs use this repo's column names (question, answer_a..g, correct_answer, category,
age_group) and the cache uses fdllm's column names (TokensUsed, Latency, ...).

Benchmarks (BENCHMARKS below): one per language, CDPK-<ISO 639 code> (2-letter when
one exists, else 3-letter: prs = Dari, nyn = Nyankore), from the English-prompt
variant (<Language>_ep, the one the multilingual leaderboard uses):

    question configs   CDPK_<Language>_ep_<category>, the 7 categories
    experiment_slug    final-899-items
    model list         configs/models/full_list_default_models_20260218.yaml

Native-prompt, translation-model experiments (argon4low), reviewed subsets and
Core-300 subsets are not published. Twi, Xhosa, Northern Sotho and French are
translated but not published yet: too few models have been run on them. To add a
language, add it to LANGUAGES here and to results_config.json.

There is no experiment folder in data/cache, so experiment_slug is set here. If the
question set changes, update n_items in results_config.json and experiment_slug
here: the run stops when the item count differs from n_items.

Only data/cache (the shared DVC cache) is read, never data/cache_local: the result
files must be reproducible by anyone who runs `dvc pull`. Run scripts/merge_cache.py
and push the cache before publishing new runs.

Items: the test rows of the 7 per-category question configs. The few-shot examples
are in separate dev files; test items identical to one of them, and repeated test
items, are dropped as in LLM_benchmark (none today). Each item's id is a short hash
of its question, choices and correct answer.

Subsets:
  subject  the dataset's category as a slug (SUBJECT_SLUGS): "Creative arts" ->
           creative-arts, ...; "General" -> gen-pk, the same slug as CDPK-en's
           "Gen PK", so subject rows join across languages
  level    from age_group; an item can be in several levels (subsets_overlap): the
           same rules as CDPK-en ("All" counts in every level)

Item rows, from data/cache/CDPK_<Language>_ep_<category>/resps_<model>.csv (one row
per test item, in order; written by benchmark_answers.evaluate_model):
  call_failed      the cache's success column is not True (an exception during the
                   call; resps and the token and latency cells are then empty)
  value:accuracy   the response parsed by the regex parser (clean_resps): 100 if it
                   equals the gold answer, 0 if not; null when it cannot be parsed
                   (bad format) or the call failed. results_config.json counts nulls
                   as wrong (null_values_included, null counts as 0), as on the
                   current multilingual leaderboard, so n_items_null is the number of
                   bad-format answers and failed calls.
  input_tokens     TokensUsed - TokensUsedCompletion
  output_tokens    TokensUsedCompletion
  reasoning_tokens TokensUsedReasoning
  latency_s        Latency
  Retries are not recorded by the runner, so the retry columns are empty.

Tokens are used as recorded in the cache. They are only right once fabdata-llm
reports them the same way for every provider, which it does not yet:
  - Gemini: TokensUsedCompletion leaves out thinking tokens, so input is
    over-counted and answer (output - reasoning) can be negative. fabdata-llm PR 55
    fixes new calls; cached rows need completion += reasoning.
  - Grok: the same (completion is the answer only). Not covered by PR 55.
  - Claude: TokensUsedReasoning may not be a real count (often a constant 25).
  Today about 20 models have rows with negative answer tokens (Gemini, Grok, some
  Claude, DeepSeek V4 Flash, Qwen 3, OLMo 3 Think). scripts/upload_results.py warns
  about them; they do not stop the upload.

Only models in the benchmark's model list are published: a model dropped from that
list can still have files in the cache. A listed model with no cache file (not run
yet) or with cache files for only some categories (e.g. a run in progress) is left
out and reported.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdpk.benchmark_answers import clean_answers, clean_resps
from cdpk.benchmark_constants import CACHE_GLOBAL_DIR
from cdpk.benchmark_run import load_from_config
from cdpk.results_files import (
    SUBSET_VALUE_SEPARATOR,
    get_benchmark,
    load_results_config,
    write_results_files,
)

# The shared DVC cache only (never data/cache_local).
CACHE_DIR = CACHE_GLOBAL_DIR
CONFIG_FILE = ROOT / "results_config.json"

# The metric these benchmarks publish, and what a null item counts as (its
# null_meaning in results_config.json: bad format or failed call = wrong).
METRIC_SLUG = "accuracy"
NULL_VALUE_BY_METRIC = {METRIC_SLUG: 0.0}

# Suffixes of the per-category question configs, configs/questions/CDPK_<slug>_<cat>.yaml
CATEGORIES = (
    "science",
    "literacy",
    "creative_arts",
    "maths",
    "social_studies",
    "technology",
    "general",
)

# benchmark_slug -> language slug (data/<slug>/, CDPK_<slug>_<category>).
LANGUAGES = {
    "CDPK-ar": "Arabic_ep",
    "CDPK-prs": "Dari_ep",
    "CDPK-ha": "Hausa_ep",
    "CDPK-lg": "Luganda_ep",
    "CDPK-nyn": "Nyankore_ep",
    "CDPK-ps": "Pashto_ep",
    "CDPK-sw": "Swahili_ep",
    "CDPK-yo": "Yoruba_ep",
}

# The models list of the multilingual leaderboard (as in create_results.py).
MODELS_CONFIG = "full_list_default_models_20260218"


@dataclass(frozen=True)
class BenchmarkConfig:
    benchmark_slug: str
    # There is no experiment folder in data/cache, so the experiment is named here.
    experiment_slug: str
    question_configs: tuple[str, ...]
    models_config: str
    # n_items and the subsets to publish are set in results_config.json.


BENCHMARKS = {
    slug: BenchmarkConfig(
        benchmark_slug=slug,
        experiment_slug="final-899-items",
        question_configs=tuple(f"CDPK_{language}_{cat}" for cat in CATEGORIES),
        models_config=MODELS_CONFIG,
    )
    for slug, language in LANGUAGES.items()
}


def _show(path: Path) -> str:
    """Path relative to the repo root when inside it."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


# ------------------------------------------------------------------------------ items


def is_primary(age_group) -> bool:
    """Same rule as CDPK-en (LLM_benchmark's write_results_files.py)."""
    if pd.isna(age_group):
        return False
    return ("Primary" in age_group and "Pre-Primary" not in age_group) or age_group == "All"


def is_secondary(age_group) -> bool:
    if pd.isna(age_group):
        return False
    return "Secondary" in age_group or age_group == "All"


def is_pre_primary(age_group) -> bool:
    """Same pattern ('All' counts in every level)."""
    if pd.isna(age_group):
        return False
    return "pre-primary" in age_group.lower() or age_group == "All"


# level slug (results_config.json) -> item flag column. Levels overlap: an item can
# be in several.
LEVELS = {"pre-primary": "is_pre_primary", "primary": "is_primary", "secondary": "is_secondary"}

# The dataset's category -> subject slug (results_config.json). "General" is CDPK-en's
# "Gen PK", so it gets the same slug.
SUBJECT_SLUGS = {
    "Creative arts": "creative-arts",
    "General": "gen-pk",
    "Literacy": "literacy",
    "Maths": "maths",
    "Science": "science",
    "Social studies": "social-studies",
    "Technology": "technology",
}


def subject_slug(category: str) -> str:
    """The subject slug of a dataset category, e.g. 'General' -> 'gen-pk'.

    Raises ValueError on a category not in SUBJECT_SLUGS.
    """
    name = str(category).strip()
    if name not in SUBJECT_SLUGS:
        raise ValueError(f"category {name!r} is not in SUBJECT_SLUGS {sorted(SUBJECT_SLUGS)}")
    return SUBJECT_SLUGS[name]


def item_hash(row: pd.Series, columns: list[str]) -> str:
    text = "\x1f".join("" if pd.isna(row[c]) else str(row[c]).strip() for c in columns)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def load_items(questions_config: str, models_config: str) -> tuple[pd.DataFrame, dict, set]:
    """Test items of one question config, in the cache's row order.

    Returns the items (``position`` = row in the cache file), the model list, and the
    item ids of the few-shot examples shown in the prompt.
    """
    df, config, models = load_from_config(questions_config, models_config)
    n_examples = len(config["example_rows"] or [])
    id_columns = (
        ["question"]
        + [c for c in df.columns if str(c).startswith("answer_")]
        + ["correct_answer"]
    )
    ids = df.apply(item_hash, axis=1, columns=id_columns)
    few_shot_ids = set(ids.iloc[:n_examples])

    test = df.iloc[n_examples:].reset_index(drop=True)
    items = pd.DataFrame(
        {
            "item_id": ids.iloc[n_examples:].to_numpy(),
            "position": range(len(test)),
            "questions_config": questions_config,
            "gold": test["correct_answer"].astype(str).apply(clean_answers),
            "subject": test["category"].apply(subject_slug),
            "is_pre_primary": test["age_group"].apply(is_pre_primary),
            "is_primary": test["age_group"].apply(is_primary),
            "is_secondary": test["age_group"].apply(is_secondary),
        }
    )
    return items, models, few_shot_ids


def load_benchmark_items(cfg: BenchmarkConfig) -> tuple[pd.DataFrame, list[str]]:
    """All items of a benchmark, flagged ``keep`` unless duplicated, and its model list.

    Test items identical to a few-shot example and repeated test items (keeping the
    first) are not kept, as LLM_benchmark does for CDPK-en and SEND-en. The item
    count is checked against n_items when the files are written.
    """
    parts, few_shot_ids, models = [], set(), None
    for qc in cfg.question_configs:
        items, models_dict, fs_ids = load_items(qc, cfg.models_config)
        parts.append(items)
        few_shot_ids |= fs_ids
        models = list(models_dict)
    items = pd.concat(parts, ignore_index=True)
    items["keep"] = ~items["item_id"].isin(few_shot_ids) & ~items["item_id"].duplicated()
    return items, models


# ----------------------------------------------------------------------------- scores


def read_responses(questions_config: str, model_id: str) -> pd.DataFrame | None:
    """One model's cache file for one question config, from CACHE_DIR (data/cache)
    only; None if there is none."""
    path = CACHE_DIR / questions_config / f"resps_{model_id}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def cached_models(cfg: BenchmarkConfig) -> set[str]:
    """Models with a cache file in any of the benchmark's question configs."""
    return {
        path.stem.removeprefix("resps_")
        for qc in cfg.question_configs
        for path in (CACHE_DIR / qc).glob("resps_*.csv")
    }


# cache columns copied to the scores (NaN when the cache file does not have them)
CACHE_COLUMNS = (
    "resps",
    "success",
    "Latency",
    "TokensUsed",
    "TokensUsedCompletion",
    "TokensUsedReasoning",
)


def score_items(
    cfg: BenchmarkConfig, items: pd.DataFrame, models: list[str]
) -> tuple[pd.DataFrame, list[str], dict[str, list[str]], list[str]]:
    """One row per (model, kept item): the item, its cached response and its score.

    Only models with a cache file for every question config are scored. Models with
    none (not run yet) and models with only some (e.g. a run in progress) are left
    out and reported. A cache file with the wrong number of rows stops the run.

    Returns:
        (scores: the items with model_slug, the CACHE_COLUMNS (NaN when absent from
         the file) and pred, the parsed answer (None when unparseable),
         listed models with no cache,
         {listed model with a partial cache: its missing question configs},
         cached models that are not listed).
    """
    rows, listed_not_cached, partly_cached, errors = [], [], {}, []
    for model in models:
        resps = {qc: read_responses(qc, model) for qc in cfg.question_configs}
        missing = [qc for qc, r in resps.items() if r is None]
        if len(missing) == len(resps):
            listed_not_cached.append(model)
            continue
        if missing:
            partly_cached[model] = missing
            continue
        model_errors = []
        for qc, r in resps.items():
            n_items = int((items["questions_config"] == qc).sum())
            if len(r) != n_items:
                model_errors.append(f"{model}: {qc} cache has {len(r)} rows, expected {n_items}")
        if model_errors:
            errors.extend(model_errors)
            continue
        parts = []
        for qc, cache in resps.items():
            qc_items = items[items["questions_config"] == qc].reset_index(drop=True)
            qc_cache = cache.reindex(columns=list(CACHE_COLUMNS)).iloc[qc_items["position"]]
            parts.append(pd.concat([qc_items, qc_cache.reset_index(drop=True)], axis=1))
        model_items = pd.concat(parts, ignore_index=True)
        model_items["model_slug"] = model
        rows.append(model_items[model_items["keep"]])
    if errors:
        raise ValueError("Cannot score responses:\n" + "\n".join(f"- {e}" for e in errors))
    if not rows:
        raise SystemExit(f"ERROR: {cfg.benchmark_slug}: no listed model has cached responses")

    scores = pd.concat(rows, ignore_index=True)
    scores["pred"] = scores["resps"].apply(clean_resps)
    cached_not_listed = sorted(cached_models(cfg) - set(models))
    return scores, listed_not_cached, partly_cached, cached_not_listed


def item_rows(scores: pd.DataFrame, experiment_slug: str, subset_keys: Sequence[str]) -> pd.DataFrame:
    """The item rows of the results schema (section 3.2), from score_items' scores.

    See the module docstring for how each column is read from the cache.
    """
    # success is a bool, or a float/str once files with and without it are combined
    is_success = scores["success"].map(lambda v: str(v).strip().lower() in ("true", "1", "1.0"))
    call_failed = scores["success"].notna() & ~is_success
    is_null = scores["pred"].isna() | call_failed
    is_correct = scores["pred"] == scores["gold"]
    total = pd.to_numeric(scores["TokensUsed"], errors="coerce")
    completion = pd.to_numeric(scores["TokensUsedCompletion"], errors="coerce")
    rows = pd.DataFrame(
        {
            "experiment_slug": experiment_slug,
            "model_slug": scores["model_slug"],
            "item_id": scores["item_id"],
            "call_failed": call_failed,
            f"value:{METRIC_SLUG}": (is_correct * 100.0).where(~is_null),
            "input_tokens": total - completion,
            "output_tokens": completion,
            "reasoning_tokens": pd.to_numeric(scores["TokensUsedReasoning"], errors="coerce"),
            "latency_s": pd.to_numeric(scores["Latency"], errors="coerce"),
        }
    )
    for key in subset_keys:
        if key == "subject":
            rows["subset:subject"] = scores["subject"]
        elif key == "level":
            rows["subset:level"] = scores[list(LEVELS.values())].apply(
                lambda flags: SUBSET_VALUE_SEPARATOR.join(
                    level for level, flag in LEVELS.items() if flags[flag]
                ),
                axis=1,
            )
        else:
            raise ValueError(f"subset key '{key}': this script computes only subject and level")
    return rows


# ------------------------------------------------------------------------------- main


def write_benchmark(cfg: BenchmarkConfig, *, config_path: Path, out_root: Path) -> list[Path]:
    """Write the three result files of one benchmark to <out_root>/<benchmark_slug>/.

    Prints what was published and which models were left out. Returns the paths of
    the metadata, metric_data and response_data files.
    """
    slug = cfg.benchmark_slug
    print(f"\n== {slug} ({cfg.experiment_slug}) ==")
    config = load_results_config(config_path)
    benchmark = get_benchmark(config, slug)
    subset_keys = [subset["subset_key"] for subset in benchmark["subsets"]]

    items, models = load_benchmark_items(cfg)
    scores, listed_not_cached, partly_cached, cached_not_listed = score_items(cfg, items, models)
    rows = item_rows(scores, cfg.experiment_slug, subset_keys)
    paths = write_results_files(
        config, slug, rows, out_root / slug, null_value_by_metric=NULL_VALUE_BY_METRIC
    )

    n_null = int(rows[f"value:{METRIC_SLUG}"].isna().sum())
    print(
        f"{slug}: {rows['model_slug'].nunique()} models, {rows['item_id'].nunique()} items, "
        f"{n_null} null items (bad format or failed call; {int(rows['call_failed'].sum())} "
        "failed calls)"
    )
    if listed_not_cached:
        print(f"  in {cfg.models_config}.yaml but not in the cache: {', '.join(listed_not_cached)}")
    for model, missing in partly_cached.items():
        print(f"  WARNING: {model} left out, no cache file for {', '.join(missing)} (still running?)")
    if cached_not_listed:
        print(
            f"  in the cache but not in {cfg.models_config}.yaml (left out): "
            + ", ".join(cached_not_listed)
        )
    for path in paths:
        print(f"  -> {_show(path)}")
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line and write the result files of each selected benchmark.

    `argv` defaults to the real command line; tests pass their own.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=list(BENCHMARKS),
        help="only write this benchmark (repeatable; default: all)",
    )
    parser.add_argument("--config", type=Path, default=CONFIG_FILE)
    parser.add_argument("--out-root", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    for slug in args.benchmark or list(BENCHMARKS):
        write_benchmark(BENCHMARKS[slug], config_path=args.config, out_root=args.out_root)


if __name__ == "__main__":
    main()
