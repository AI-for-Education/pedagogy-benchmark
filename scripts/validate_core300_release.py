"""Validate a declared multilingual Core300 release before evaluation or publication."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs" / "releases" / "core300-human-reviewed-v1.yaml"
EXPECTED_SPLITS = {"dev": 21, "test": 300}
REQUIRED_COLUMNS = [
    "question_id",
    "split",
    "question",
    "answer_a",
    "answer_b",
    "answer_c",
    "answer_d",
    "answer_e",
    "answer_f",
    "answer_g",
    "correct_answer",
    "category",
    "pedagogical_subdomain",
    "age_group",
    "year",
    "secondary_category",
]
SHARED_COLUMNS = [
    "question_id",
    "split",
    "correct_answer",
    "category",
    "pedagogical_subdomain",
    "age_group",
    "year",
    "secondary_category",
]


class ReleaseValidationError(ValueError):
    """Raised when a release violates the frozen Core300 contract."""


def load_manifest(path: Path) -> dict:
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("languages"), dict):
        raise ReleaseValidationError(f"{path}: missing languages mapping")
    if manifest.get("scored_items") != EXPECTED_SPLITS["test"]:
        raise ReleaseValidationError(f"{path}: scored_items must be 300")
    if manifest.get("few_shot_items") != EXPECTED_SPLITS["dev"]:
        raise ReleaseValidationError(f"{path}: few_shot_items must be 21")
    return manifest


def read_split(path: Path, split: str, language_code: str) -> pd.DataFrame:
    if not path.is_file():
        raise ReleaseValidationError(
            f"{language_code}/{split}: missing {path}; run `uv run dvc pull {path}.dvc`"
        )
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ReleaseValidationError(f"{path}: missing columns {missing}")
    if len(frame) != EXPECTED_SPLITS[split]:
        raise ReleaseValidationError(
            f"{path}: expected {EXPECTED_SPLITS[split]} rows, found {len(frame)}"
        )
    if frame["question_id"].nunique() != len(frame):
        raise ReleaseValidationError(f"{path}: duplicate question_id values")
    if set(frame["split"]) != {split}:
        raise ReleaseValidationError(f"{path}: split column must contain only {split!r}")
    blanks = {
        column: int(frame[column].str.strip().eq("").sum())
        for column in ["question", "answer_a", "answer_b", "answer_c", "answer_d"]
    }
    blanks = {column: count for column, count in blanks.items() if count}
    if blanks:
        raise ReleaseValidationError(f"{path}: blank required text {blanks}")
    invalid_answers = sorted(set(frame["correct_answer"]) - set("ABCD"))
    if invalid_answers:
        raise ReleaseValidationError(f"{path}: invalid correct answers {invalid_answers}")
    return frame[REQUIRED_COLUMNS]


def validate_release(manifest_path: Path = DEFAULT_MANIFEST) -> dict[str, dict[str, int]]:
    manifest_path = manifest_path.resolve()
    manifest = load_manifest(manifest_path)
    loaded: dict[str, dict[str, pd.DataFrame]] = {}

    for language_code, details in manifest["languages"].items():
        if details.get("provenance") not in {"human-reviewed", "machine-translated"}:
            raise ReleaseValidationError(
                f"{language_code}: provenance must be human-reviewed or machine-translated"
            )
        loaded[language_code] = {}
        for split in EXPECTED_SPLITS:
            path = ROOT / details[split]
            loaded[language_code][split] = read_split(path, split, language_code)

    reference_code = next(iter(loaded))
    for split in EXPECTED_SPLITS:
        reference = loaded[reference_code][split][SHARED_COLUMNS].reset_index(drop=True)
        for language_code, frames in loaded.items():
            candidate = frames[split][SHARED_COLUMNS].reset_index(drop=True)
            if not candidate.equals(reference):
                raise ReleaseValidationError(
                    f"{language_code}/{split}: IDs, order, answer keys or metadata differ "
                    f"from {reference_code}"
                )

    reference_ids = {
        split: set(loaded[reference_code][split]["question_id"]) for split in EXPECTED_SPLITS
    }
    overlap = reference_ids["dev"] & reference_ids["test"]
    if overlap:
        raise ReleaseValidationError(f"dev/test IDs overlap: {sorted(overlap)[:10]}")

    return {
        language_code: {split: len(frame) for split, frame in frames.items()}
        for language_code, frames in loaded.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    counts = validate_release(args.manifest)
    for language_code, splits in counts.items():
        print(f"PASS {language_code}: {splits['dev']} dev + {splits['test']} test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
