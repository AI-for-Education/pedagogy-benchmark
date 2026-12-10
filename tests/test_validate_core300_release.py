import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import yaml


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_core300_release.py"
SPEC = importlib.util.spec_from_file_location("validate_core300_release", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def row(question_id: str, split: str) -> dict[str, str]:
    return {
        "question_id": question_id,
        "split": split,
        "question": f"Question {question_id}",
        "answer_a": "A text",
        "answer_b": "B text",
        "answer_c": "C text",
        "answer_d": "D text",
        "answer_e": "",
        "answer_f": "",
        "answer_g": "",
        "correct_answer": "ABCD"[int(question_id) % 4],
        "category": "Science",
        "pedagogical_subdomain": "Assessment",
        "age_group": "Primary",
        "year": "2021",
        "secondary_category": "",
    }


def make_release(tmp_path: Path) -> Path:
    languages = {}
    for language in ("kri", "swa-tz"):
        language_root = tmp_path / language
        language_root.mkdir()
        for split, count, offset in (("dev", 21, 0), ("test", 300, 1000)):
            pd.DataFrame([row(str(offset + index), split) for index in range(count)]).to_csv(
                language_root / f"{split}.csv", index=False
            )
        languages[language] = {
            "name": language,
            "provenance": "human-reviewed",
            "dev": str(language_root / "dev.csv"),
            "test": str(language_root / "test.csv"),
        }
    manifest = {
        "scored_items": 300,
        "few_shot_items": 21,
        "languages": languages,
    }
    path = tmp_path / "release.yaml"
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return path


def test_valid_release(tmp_path):
    manifest = make_release(tmp_path)
    assert MODULE.validate_release(manifest) == {
        "kri": {"dev": 21, "test": 300},
        "swa-tz": {"dev": 21, "test": 300},
    }


def test_rejects_cross_language_answer_drift(tmp_path):
    manifest = make_release(tmp_path)
    path = tmp_path / "swa-tz" / "test.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.loc[0, "correct_answer"] = "A" if frame.loc[0, "correct_answer"] != "A" else "B"
    frame.to_csv(path, index=False)
    with pytest.raises(MODULE.ReleaseValidationError, match="answer keys"):
        MODULE.validate_release(manifest)
