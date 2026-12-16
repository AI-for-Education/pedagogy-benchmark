"""Build native Fab Bench inputs from a versioned CDPK Core300 release."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml
from fab_benchmark_runner import ModelInput, write_inputs

from .benchmark_constants import ROOT


CHOICE_LABELS = tuple("ABCDEFG")
PROVENANCE_TYPES = {"human-reviewed", "machine-translated"}


@dataclass(frozen=True)
class ReleaseLanguage:
    """One language declared by an immutable benchmark release."""

    code: str
    name: str
    provenance: str
    dev_path: Path
    test_path: Path


@dataclass(frozen=True)
class Core300Release:
    """Fields needed to turn a release manifest into model calls."""

    benchmark_id: str
    version: str
    scored_items: int
    few_shot_items: int
    languages: tuple[ReleaseLanguage, ...]


def _repo_path(value: str, manifest_path: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    repo_path = ROOT / path
    if repo_path.exists():
        return repo_path
    return manifest_path.parent / path


def load_release(manifest_path: Path) -> Core300Release:
    """Load the common release contract used by reviewed and MT datasets."""

    manifest_path = manifest_path.resolve()
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Release manifest must be a mapping: {manifest_path}")

    languages = []
    for code, details in payload.get("languages", {}).items():
        provenance = details.get("provenance")
        if provenance not in PROVENANCE_TYPES:
            raise ValueError(
                f"{code}: provenance must be one of {sorted(PROVENANCE_TYPES)}"
            )
        languages.append(
            ReleaseLanguage(
                code=str(code),
                name=str(details["name"]),
                provenance=provenance,
                dev_path=_repo_path(details["dev"], manifest_path),
                test_path=_repo_path(details["test"], manifest_path),
            )
        )
    if not languages:
        raise ValueError("Release manifest declares no languages")

    return Core300Release(
        benchmark_id=str(payload["benchmark_id"]),
        version=str(payload["benchmark_version"]),
        scored_items=int(payload["scored_items"]),
        few_shot_items=int(payload["few_shot_items"]),
        languages=tuple(languages),
    )


def _read_split(path: Path, expected_split: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Release data is missing: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {
        "question_id",
        "split",
        "question",
        "correct_answer",
        "category",
        *(f"answer_{label.lower()}" for label in CHOICE_LABELS),
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path}: missing required columns {missing}")
    if set(frame["split"]) != {expected_split}:
        raise ValueError(f"{path}: every row must have split={expected_split!r}")
    if frame["question_id"].duplicated().any():
        raise ValueError(f"{path}: duplicate question IDs")
    return frame


def _choices(row: pd.Series) -> list[tuple[str, str]]:
    choices = [
        (label, row[f"answer_{label.lower()}"])
        for label in CHOICE_LABELS
        if row[f"answer_{label.lower()}"]
    ]
    if [label for label, _ in choices[:4]] != list("ABCD"):
        raise ValueError(f"Question {row['question_id']} must contain answers A-D")
    expected = list(CHOICE_LABELS[: len(choices)])
    if [label for label, _ in choices] != expected:
        raise ValueError(f"Question {row['question_id']} has non-contiguous choices")
    return choices


def format_question(row: pd.Series) -> str:
    """Render one multiple-choice question exactly once."""

    lines = [row["question"]]
    lines.extend(f"{label}. {text}" for label, text in _choices(row))
    return "\n".join(lines)


def render_prompt(
    language_name: str, examples: pd.DataFrame, question: pd.Series
) -> str:
    """Render the V2 English-instruction, target-language few-shot prompt."""

    parts = [
        (
            "The following instructions are in English, but the example questions "
            f"and the final question to be answered are in {language_name}."
        ),
        "The following are example multiple choice questions (with answers).",
    ]
    for _, example in examples.iterrows():
        parts.append(f"{format_question(example)}\n{example['correct_answer']}")
    parts.extend(
        [
            "Answer the following real question using same answer format:",
            format_question(question),
            (
                "Only answer the real question.\n"
                "Only provide the letter for your answer.\n"
                "Stop exactly after the letter."
            ),
        ]
    )
    return "\n\n".join(parts)


def benchmark_item_id(release: Core300Release, language: str, question_id: str) -> str:
    """Namespace call identity by immutable release and language."""

    return f"{release.benchmark_id}::{release.version}::{language}::{question_id}"


def build_inputs(manifest_path: Path) -> list[ModelInput]:
    """Build every scored call for all languages in one release."""

    release = load_release(manifest_path)
    inputs: list[ModelInput] = []
    seen_ids: set[str] = set()

    for language in release.languages:
        dev = _read_split(language.dev_path, "dev")
        test = _read_split(language.test_path, "test")
        if len(dev) != release.few_shot_items:
            raise ValueError(
                f"{language.code}: expected {release.few_shot_items} dev items, found {len(dev)}"
            )
        if len(test) != release.scored_items:
            raise ValueError(
                f"{language.code}: expected {release.scored_items} test items, found {len(test)}"
            )

        category_examples = {
            category: rows.reset_index(drop=True)
            for category, rows in dev.groupby("category", sort=False)
        }
        wrong_counts = {
            category: len(rows)
            for category, rows in category_examples.items()
            if len(rows) != 3
        }
        if wrong_counts:
            raise ValueError(
                f"{language.code}: expected three dev examples per category; found {wrong_counts}"
            )

        for _, question in test.iterrows():
            category = question["category"]
            if category not in category_examples:
                raise ValueError(
                    f"{language.code}: no dev examples for category {category!r}"
                )
            item_id = benchmark_item_id(
                release, language.code, question["question_id"]
            )
            if item_id in seen_ids:
                raise ValueError(f"Duplicate benchmark item ID: {item_id}")
            seen_ids.add(item_id)
            inputs.append(
                ModelInput(
                    benchmark_item_id=item_id,
                    prompt=render_prompt(
                        language.name, category_examples[category], question
                    ),
                    system_prompt=None,
                )
            )

    expected = release.scored_items * len(release.languages)
    if len(inputs) != expected:
        raise ValueError(f"Expected {expected} inputs, built {len(inputs)}")
    return inputs


def write_benchmark_inputs(manifest_path: Path, destination: Path) -> Path:
    """Write checked Fab Bench JSONL for an immutable release."""

    return write_inputs(build_inputs(manifest_path), destination)
