"""Score native Fab Bench responses for a versioned CDPK Core300 release."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fab_benchmark_runner import load_results
from fab_benchmark_runner.records import read_model_records, results_path

from .benchmark_answers import clean_answers, clean_resps
from .fab_bench_inputs import Core300Release, benchmark_item_id, load_release


def gold_items(manifest_path: Path) -> pd.DataFrame:
    """Load the complete scored set declared by one immutable release."""

    release = load_release(manifest_path)
    frames = []
    for language in release.languages:
        frame = pd.read_csv(language.test_path, dtype=str, keep_default_na=False)
        if len(frame) != release.scored_items:
            raise ValueError(
                f"{language.code}: expected {release.scored_items} gold items, "
                f"found {len(frame)}"
            )
        if frame["question_id"].duplicated().any():
            raise ValueError(f"{language.code}: duplicate gold question IDs")
        frame = frame.copy()
        frame["benchmark_item_id"] = frame["question_id"].map(
            lambda question_id: benchmark_item_id(
                release, language.code, question_id
            )
        )
        frame["benchmark_version"] = release.version
        frame["language_code"] = language.code
        frame["language"] = language.name
        frame["provenance"] = language.provenance
        frames.append(frame)

    gold = pd.concat(frames, ignore_index=True)
    expected = release.scored_items * len(release.languages)
    if len(gold) != expected or gold["benchmark_item_id"].duplicated().any():
        raise ValueError(f"Gold release must contain {expected} unique scored items")
    return gold


def parse_model_answer(output: Any) -> str | None:
    """Apply the benchmark's existing A-G response parser to native output."""

    if not isinstance(output, str) or not output.strip():
        return None
    return clean_resps(output)


def score_result_rows(
    rows: list[dict[str, Any]], model: str, manifest_path: Path
) -> pd.DataFrame:
    """Score one model, retaining all gold items as the denominator."""

    gold = gold_items(manifest_path)
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        item_id = row.get("benchmark_item_id")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(f"{model}: result row has no benchmark_item_id")
        if item_id in by_id:
            raise ValueError(f"{model}: duplicate result for {item_id}")
        by_id[item_id] = row

    gold_ids = set(gold["benchmark_item_id"])
    unknown = sorted(set(by_id) - gold_ids)
    if unknown:
        raise ValueError(f"{model}: unknown benchmark items {unknown[:5]}")

    records = []
    for question in gold.itertuples(index=False):
        result = by_id.get(question.benchmark_item_id)
        call_status = result.get("call_status") if result else "missing"
        succeeded = result is not None and call_status == "success"
        answer = parse_model_answer(result.get("output")) if succeeded else None
        expected_answer = clean_answers(question.correct_answer)
        records.append(
            {
                "model": model,
                "benchmark_version": question.benchmark_version,
                "provenance": question.provenance,
                "language_code": question.language_code,
                "language": question.language,
                "benchmark_item_id": question.benchmark_item_id,
                "question_id": question.question_id,
                "category": question.category,
                "gold_answer": expected_answer,
                "model_answer": answer,
                "has_result": result is not None,
                "call_status": call_status,
                "is_correct": answer == expected_answer,
            }
        )
    return pd.DataFrame(records)


def score_experiment(experiment_dir: Path, manifest_path: Path) -> pd.DataFrame:
    """Score every model record in a native Fab Bench experiment."""

    frames = []
    for record in read_model_records(experiment_dir):
        model = record["model"]
        rows = load_results(results_path(experiment_dir, model))
        frames.append(score_result_rows(rows, model, manifest_path))
    if not frames:
        raise ValueError(f"No model results found in {experiment_dir}")
    return pd.concat(frames, ignore_index=True)


def _summary(scored: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    return (
        scored.groupby(groups, as_index=False, dropna=False)
        .agg(
            correct=("is_correct", "sum"),
            total=("benchmark_item_id", "size"),
            coverage=("has_result", "sum"),
            missing=("call_status", lambda values: (values == "missing").sum()),
            errors=("call_status", lambda values: (values == "error").sum()),
            unparsed=(
                "model_answer",
                lambda answers: (
                    answers.isna()
                    & scored.loc[answers.index, "call_status"].eq("success")
                ).sum(),
            ),
        )
        .assign(accuracy=lambda frame: frame["correct"] / frame["total"])
    )


def language_summary(scored: pd.DataFrame) -> pd.DataFrame:
    """Return one fixed-denominator score per model and language."""

    return _summary(
        scored,
        [
            "model",
            "benchmark_version",
            "provenance",
            "language_code",
            "language",
        ],
    )


def category_summary(scored: pd.DataFrame) -> pd.DataFrame:
    """Return category scores within every model-language pair."""

    return _summary(
        scored,
        [
            "model",
            "benchmark_version",
            "provenance",
            "language_code",
            "language",
            "category",
        ],
    )
