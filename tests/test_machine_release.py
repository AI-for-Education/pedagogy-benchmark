import json
from pathlib import Path

import pandas as pd
import pytest

from cdpk.core300_source import build_translation_source
from cdpk.fab_bench_inputs import build_inputs, load_release
from cdpk.machine_release import prepare_machine_language
from scripts.translate_cdpk_gemini import TRANSLATED_COLUMNS, sha256_file
from scripts.validate_core300_release import validate_release


def test_completed_translation_becomes_a_fab_bench_release(tmp_path: Path) -> None:
    source = build_translation_source()
    translated = source.copy()
    for column in TRANSLATED_COLUMNS:
        translated[column] = "Tafsiri: " + translated[column]

    source_path = tmp_path / "english-source.csv"
    translation_path = tmp_path / "translation.csv"
    translation_manifest_path = tmp_path / "translation.manifest.json"
    release_manifest_path = tmp_path / "release.yaml"
    canonical_root = tmp_path / "canonical"
    source.to_csv(source_path, index=False)
    translated.to_csv(translation_path, index=False)
    translation_manifest_path.write_text(
        json.dumps(
            {
                "benchmark": "CDPK_CORE_300",
                "benchmark_version": "core300-v2-source-v1",
                "row_count": 321,
                "source_sha256": sha256_file(source_path),
                "output_sha256": sha256_file(translation_path),
                "language": "Test Language",
                "language_code": "tst",
                "model": "gemini-test-version",
                "prompt_version": "cdpk-core300-context-v2",
                "completed_at_utc": "2026-12-14T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    dev, test, manifest = prepare_machine_language(
        source_path=source_path,
        translation_path=translation_path,
        translation_manifest_path=translation_manifest_path,
        release_version="core300-mt-test-v1",
        language_code="tst",
        language_name="Test Language",
        release_manifest_path=release_manifest_path,
        canonical_root=canonical_root,
    )

    assert len(pd.read_csv(dev)) == 21
    assert len(pd.read_csv(test)) == 300
    assert validate_release(manifest) == {"tst": {"dev": 21, "test": 300}}
    release = load_release(manifest)
    assert release.languages[0].provenance == "machine-translated"
    assert len(build_inputs(manifest)) == 300


def test_release_refuses_to_mix_translation_models(tmp_path: Path) -> None:
    source = build_translation_source()
    translated = source.copy()
    for column in TRANSLATED_COLUMNS:
        translated[column] = "Tafsiri: " + translated[column]
    source_path = tmp_path / "source.csv"
    translation_path = tmp_path / "translation.csv"
    source.to_csv(source_path, index=False)
    translated.to_csv(translation_path, index=False)

    def manifest(path: Path, model: str, language_code: str) -> None:
        path.write_text(
            json.dumps(
                {
                    "benchmark": "CDPK_CORE_300",
                    "row_count": 321,
                    "source_sha256": sha256_file(source_path),
                    "output_sha256": sha256_file(translation_path),
                    "language": language_code,
                    "language_code": language_code,
                    "model": model,
                    "prompt_version": "v2",
                    "completed_at_utc": "2026-12-14T00:00:00+00:00",
                }
            ),
            encoding="utf-8",
        )

    first_manifest = tmp_path / "first.json"
    manifest(first_manifest, "model-a", "a")
    release_manifest = tmp_path / "release.yaml"
    prepare_machine_language(
        source_path=source_path,
        translation_path=translation_path,
        translation_manifest_path=first_manifest,
        release_version="release-v1",
        language_code="a",
        language_name="A",
        release_manifest_path=release_manifest,
        canonical_root=tmp_path / "canonical",
    )

    second_manifest = tmp_path / "second.json"
    manifest(second_manifest, "model-b", "b")
    with pytest.raises(ValueError, match="cannot mix translation models"):
        prepare_machine_language(
            source_path=source_path,
            translation_path=translation_path,
            translation_manifest_path=second_manifest,
            release_version="release-v1",
            language_code="b",
            language_name="B",
            release_manifest_path=release_manifest,
            canonical_root=tmp_path / "canonical",
        )
    assert not (tmp_path / "canonical" / "b").exists()
