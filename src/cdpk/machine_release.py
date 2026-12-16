"""Prepare completed Gemini translations for the shared V2 release contract."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from .benchmark_constants import ROOT
from .core300_source import EXPECTED_COLUMNS, sha256_file, validate_translation_source


TRANSLATED_COLUMNS = ("question", "answer_a", "answer_b", "answer_c", "answer_d")
SHARED_COLUMNS = tuple(column for column in EXPECTED_COLUMNS if column not in TRANSLATED_COLUMNS)


def _portable_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def _validate_translation(source: pd.DataFrame, translated: pd.DataFrame) -> None:
    validate_translation_source(source)
    validate_translation_source(translated)
    if not source[list(SHARED_COLUMNS)].equals(translated[list(SHARED_COLUMNS)]):
        raise ValueError(
            "Translated IDs, split, answer keys or metadata do not match the frozen source"
        )
    blanks = {
        column: int(translated[column].str.strip().eq("").sum())
        for column in TRANSLATED_COLUMNS
    }
    blanks = {column: count for column, count in blanks.items() if count}
    if blanks:
        raise ValueError(f"Translation contains blank required text: {blanks}")


def _load_translation_manifest(
    path: Path, source_path: Path, translation_path: Path
) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("benchmark") != "CDPK_CORE_300":
        raise ValueError("Translation manifest is not a Core300 V2 translation")
    if payload.get("row_count") != 321:
        raise ValueError("Translation manifest must record exactly 321 rows")
    if payload.get("source_sha256") != sha256_file(source_path):
        raise ValueError("Translation manifest source hash does not match the source CSV")
    if payload.get("output_sha256") != sha256_file(translation_path):
        raise ValueError("Translation manifest output hash does not match the translation CSV")
    for key in ("model", "prompt_version", "language", "completed_at_utc"):
        if not payload.get(key):
            raise ValueError(f"Translation manifest is missing {key}")
    return payload


def _write_release_manifest(
    path: Path,
    *,
    release_version: str,
    source_hash: str,
    model: str,
    language_code: str,
    language_name: str,
    canonical_root: Path,
) -> None:
    if path.exists():
        release = yaml.safe_load(path.read_text(encoding="utf-8"))
        if release.get("status") != "draft":
            raise ValueError(f"Published release is immutable: {path}")
        if release.get("benchmark_version") != release_version:
            raise ValueError("Existing release manifest has a different version")
        if release.get("translation_model") != model:
            raise ValueError("One MT release cannot mix translation models")
        if release.get("source_sha256") != source_hash:
            raise ValueError("One MT release cannot mix English source versions")
    else:
        release = {
            "benchmark_id": "CDPK_CORE_300",
            "benchmark_version": release_version,
            "status": "draft",
            "scored_items": 300,
            "few_shot_items": 21,
            "few_shot_policy": "three examples per category; never scored",
            "prompt_policy": "English instructions with target-language examples and questions",
            "translation_model": model,
            "source_sha256": source_hash,
            "canonical_root": _portable_path(canonical_root),
            "languages": {},
        }
    languages = release["languages"]
    if language_code in languages:
        raise ValueError(
            f"{language_code} is already frozen in {path}; use a new release version to replace it"
        )
    language_root = canonical_root / language_code
    languages[language_code] = {
        "name": language_name,
        "provenance": "machine-translated",
        "dev": _portable_path(language_root / "dev.csv"),
        "test": _portable_path(language_root / "test.csv"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(release, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def _validate_release_compatibility(
    path: Path,
    *,
    release_version: str,
    source_hash: str,
    model: str,
    language_code: str,
) -> None:
    """Reject incompatible additions before any release files are created."""

    if not path.exists():
        return
    release = yaml.safe_load(path.read_text(encoding="utf-8"))
    if release.get("status") != "draft":
        raise ValueError(f"Published release is immutable: {path}")
    if release.get("benchmark_version") != release_version:
        raise ValueError("Existing release manifest has a different version")
    if release.get("translation_model") != model:
        raise ValueError("One MT release cannot mix translation models")
    if release.get("source_sha256") != source_hash:
        raise ValueError("One MT release cannot mix English source versions")
    if language_code in release.get("languages", {}):
        raise ValueError(
            f"{language_code} is already frozen in {path}; use a new release version to replace it"
        )


def prepare_machine_language(
    *,
    source_path: Path,
    translation_path: Path,
    translation_manifest_path: Path,
    release_version: str,
    language_code: str,
    language_name: str,
    release_manifest_path: Path | None = None,
    canonical_root: Path | None = None,
) -> tuple[Path, Path, Path]:
    """Validate and add one translated language to a draft Fab Bench release."""

    source = _read(source_path)
    translated = _read(translation_path)
    _validate_translation(source, translated)
    translation_manifest = _load_translation_manifest(
        translation_manifest_path, source_path, translation_path
    )
    manifest_code = translation_manifest.get("language_code")
    if manifest_code and manifest_code != language_code:
        raise ValueError(
            f"Translation manifest language code {manifest_code!r} != {language_code!r}"
        )

    canonical_root = canonical_root or ROOT / "data/final" / release_version
    release_manifest_path = release_manifest_path or (
        ROOT / "configs/releases" / f"{release_version}.yaml"
    )
    source_hash = sha256_file(source_path)
    _validate_release_compatibility(
        release_manifest_path,
        release_version=release_version,
        source_hash=source_hash,
        model=translation_manifest["model"],
        language_code=language_code,
    )
    language_root = canonical_root / language_code
    if language_root.exists():
        raise ValueError(
            f"Release language already exists and will not be overwritten: {language_root}"
        )
    language_root.mkdir(parents=True)
    dev_path = language_root / "dev.csv"
    test_path = language_root / "test.csv"
    translated.loc[translated["split"] == "dev", list(EXPECTED_COLUMNS)].to_csv(
        dev_path, index=False
    )
    translated.loc[translated["split"] == "test", list(EXPECTED_COLUMNS)].to_csv(
        test_path, index=False
    )
    provenance = {
        "benchmark_version": release_version,
        "language_code": language_code,
        "language": language_name,
        "provenance": "machine-translated",
        "translation_model": translation_manifest["model"],
        "translation_prompt_version": translation_manifest["prompt_version"],
        "completed_at_utc": translation_manifest["completed_at_utc"],
        "source_sha256": source_hash,
        "translation_sha256": sha256_file(translation_path),
        "translation_manifest_sha256": sha256_file(translation_manifest_path),
    }
    provenance_path = language_root / "provenance.json"
    provenance_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    _write_release_manifest(
        release_manifest_path,
        release_version=release_version,
        source_hash=source_hash,
        model=translation_manifest["model"],
        language_code=language_code,
        language_name=language_name,
        canonical_root=canonical_root,
    )
    return dev_path, test_path, release_manifest_path
