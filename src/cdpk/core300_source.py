"""Build and validate the frozen English source package for CDPK Core300 V2."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from .benchmark_constants import ROOT


FULL_CDPK = ROOT / "data/pedagogy_benchmark_full_datasets/pedagogy_benchmark_cdpk.csv"
CORE_IDS = ROOT / "data/final_300_original_question_indices.csv"
FEW_SHOT_IDS = ROOT / "data/few_shot_examples_idx_dict.json"
TRANSLATION_SOURCE_DIR = ROOT / "build/translations/core300-v2"
TRANSLATION_SOURCE = TRANSLATION_SOURCE_DIR / "english-source.csv"
TRANSLATION_SOURCE_MANIFEST = TRANSLATION_SOURCE_DIR / "english-source.manifest.json"
EXPECTED_COLUMNS = (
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
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _few_shot_ids(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    ids = [
        int(question_id)
        for category, category_ids in payload.items()
        if category.startswith("CDPK_") and category != "CDPK_send"
        for question_id in category_ids
    ]
    if len(ids) != 21 or len(set(ids)) != 21:
        raise ValueError(f"Expected 21 unique CDPK few-shot IDs; found {len(ids)}")
    return ids


def validate_translation_source(frame: pd.DataFrame) -> None:
    """Enforce the immutable 21-dev/300-test translation contract."""

    missing = sorted(set(EXPECTED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Translation source is missing columns: {missing}")
    counts = frame["split"].value_counts().to_dict()
    if counts != {"test": 300, "dev": 21}:
        raise ValueError(f"Expected 21 dev and 300 test rows; found {counts}")
    if frame["question_id"].astype(str).duplicated().any():
        raise ValueError("Translation source contains duplicate question IDs")
    required_text = ["question", "answer_a", "answer_b", "answer_c", "answer_d"]
    blanks = {
        column: int(frame[column].fillna("").astype(str).str.strip().eq("").sum())
        for column in required_text
    }
    blanks = {column: count for column, count in blanks.items() if count}
    if blanks:
        raise ValueError(f"Translation source has blank required text: {blanks}")
    if set(frame["correct_answer"].astype(str)) - set("ABCD"):
        raise ValueError("Translation source contains an invalid correct answer")


def build_translation_source(
    full_cdpk: Path = FULL_CDPK,
    core_ids_path: Path = CORE_IDS,
    few_shot_path: Path = FEW_SHOT_IDS,
) -> pd.DataFrame:
    """Select the exact English items translated and later evaluated in V2."""

    full = pd.read_csv(full_cdpk, dtype={"question_id": str}, keep_default_na=False)
    if full["question_id"].duplicated().any():
        raise ValueError("Full English CDPK contains duplicate question IDs")
    indexed = full.set_index("question_id", drop=False)

    dev_ids = [str(value) for value in _few_shot_ids(few_shot_path)]
    core_ids = pd.read_csv(core_ids_path, dtype=str)["original_question_id"].tolist()
    if len(core_ids) != 300 or len(set(core_ids)) != 300:
        raise ValueError(f"Expected 300 unique Core300 IDs; found {len(core_ids)}")
    overlap = set(dev_ids) & set(core_ids)
    if overlap:
        raise ValueError(f"Core300 and few-shot IDs overlap: {sorted(overlap)[:10]}")
    missing = sorted((set(dev_ids) | set(core_ids)) - set(indexed.index))
    if missing:
        raise ValueError(f"English CDPK is missing selected IDs: {missing[:10]}")

    dev = indexed.loc[dev_ids].copy()
    dev.insert(1, "split", "dev")
    test = indexed.loc[core_ids].copy()
    test.insert(1, "split", "test")
    selected = pd.concat([dev, test], ignore_index=True)[list(EXPECTED_COLUMNS)]
    validate_translation_source(selected)
    return selected


def write_translation_source(
    destination: Path = TRANSLATION_SOURCE,
    manifest_path: Path = TRANSLATION_SOURCE_MANIFEST,
) -> tuple[Path, Path]:
    """Write the deterministic source CSV and its source-provenance manifest."""

    frame = build_translation_source()
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    manifest = {
        "benchmark_id": "CDPK_CORE_300",
        "benchmark_version": "core300-v2-source-v1",
        "row_count": len(frame),
        "few_shot_items": 21,
        "scored_items": 300,
        "source_csv": str(destination),
        "source_sha256": sha256_file(destination),
        "full_cdpk_sha256": sha256_file(FULL_CDPK),
        "core_ids_sha256": sha256_file(CORE_IDS),
        "few_shot_ids_sha256": sha256_file(FEW_SHOT_IDS),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination, manifest_path
