import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import yaml


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_cdpk_core300_reviewed.py"
SPEC = importlib.util.spec_from_file_location("prepare_cdpk_core300_reviewed", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def build_inputs(tmp_path: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    categories = MODULE.CATEGORIES
    rows = []
    question_id = 0
    for category in categories:
        for _ in range(3):
            rows.append(_canonical_row(question_id, "dev", category, "English"))
            question_id += 1
    for index in range(300):
        rows.append(_canonical_row(question_id, "test", categories[index % len(categories)], "English"))
        question_id += 1

    canonical = pd.DataFrame(rows, columns=MODULE.CANONICAL_COLUMNS)
    machine = canonical.copy()
    machine["question"] = machine["question"].str.replace("English", "Machine", regex=False)
    for letter in "abcd":
        machine[f"answer_{letter}"] = machine[f"answer_{letter}"].str.replace(
            "English", "Machine", regex=False
        )

    canonical_path = tmp_path / "english.csv"
    machine_path = tmp_path / "machine.csv"
    canonical.to_csv(canonical_path, index=False)
    machine.to_csv(machine_path, index=False)

    export_paths = {}
    for split in ("dev", "test"):
        source = canonical.loc[canonical["split"].eq(split)].reset_index(drop=True)
        translated = machine.loc[machine["split"].eq(split)].reset_index(drop=True)
        export = pd.DataFrame(
            {
                "item_id": [
                    f"cdpk_core_300-kri-{MODULE.category_slug(row.category)}-{split}-{int(row.question_id):04d}"
                    for row in source.itertuples()
                ],
                "benchmark_id": MODULE.BENCHMARK_ID,
                "language_code": "KRI",
                "split": split,
                "source_question": source["question"],
                "source_answer_A": source["answer_a"],
                "source_answer_B": source["answer_b"],
                "source_answer_C": source["answer_c"],
                "source_answer_D": source["answer_d"],
                "machine_translation_question": translated["question"],
                "final_question": translated["question"] + " reviewed",
                "final_passage": "",
                "final_answer_A": translated["answer_a"] + " reviewed",
                "final_answer_B": translated["answer_b"] + " reviewed",
                "final_answer_C": translated["answer_c"] + " reviewed",
                "final_answer_D": translated["answer_d"] + " reviewed",
                "final_expected_answer": source["correct_answer"],
                "corrected": "yes",
                "corrected_fields": "question",
                "resolved_by": "reviewer@example.com",
                "adjudicator_comment": "private",
                "qa_status": "human_verified",
                "review_count": "2/2",
                "adjudication_reasons": "",
            }
        )
        path = tmp_path / f"{split}.csv"
        export.to_csv(path, index=False)
        export_paths[split] = path
    return canonical_path, machine_path, export_paths


def _canonical_row(question_id: int, split: str, category: str, prefix: str) -> dict:
    return {
        "question_id": str(question_id),
        "split": split,
        "question": f"{prefix} question {question_id}",
        "answer_a": f"{prefix} A {question_id}",
        "answer_b": f"{prefix} B {question_id}",
        "answer_c": f"{prefix} C {question_id}",
        "answer_d": f"{prefix} D {question_id}",
        "answer_e": "",
        "answer_f": "",
        "answer_g": "",
        "correct_answer": "ABCD"[question_id % 4],
        "category": category,
        "pedagogical_subdomain": "Assessment",
        "age_group": "Primary",
        "year": "2021",
        "secondary_category": "",
    }


def run_prepare(tmp_path: Path, **overrides):
    canonical, machine, exports = build_inputs(tmp_path)
    kwargs = {
        "test_export_path": exports["test"],
        "dev_export_path": exports["dev"],
        "canonical_english_path": canonical,
        "machine_translation_path": machine,
        "language_code": "kri",
        "platform_language_code": "KRI",
        "language_name": "Krio",
        "language_key": "krio_core300_reviewed_v1_ep",
        "slug": "Krio_Core300_HumanReviewed_v1_ep",
        "translation_model": "gemini-3.1-pro",
        "final_root": tmp_path / "final",
        "hf_root": tmp_path / "hf",
        "data_root": tmp_path / "data",
        "configs_root": tmp_path / "configs",
    }
    kwargs.update(overrides)
    return MODULE.prepare_language(**kwargs), kwargs


def test_prepares_evaluation_and_public_outputs(tmp_path):
    provenance, _ = run_prepare(tmp_path)
    assert provenance["splits"] == {"dev": 21, "test": 300}

    final_dev = pd.read_csv(tmp_path / "final/kri/dev.csv", dtype=str, keep_default_na=False)
    final_test = pd.read_csv(tmp_path / "final/kri/test.csv", dtype=str, keep_default_na=False)
    assert len(final_dev) == 21
    assert len(final_test) == 300
    assert final_dev["question"].str.endswith(" reviewed").all()

    public_test = pd.read_csv(tmp_path / "hf/kri/test.csv", dtype=str, keep_default_na=False)
    assert list(public_test.columns) == MODULE.PUBLIC_COLUMNS
    assert "resolved_by" not in public_test.columns
    assert "adjudicator_comment" not in public_test.columns
    assert "translation_model" not in public_test.columns
    assert "review_status" not in public_test.columns
    assert (tmp_path / "hf/README.md").exists()
    assert not (tmp_path / "hf/kri/provenance.json").exists()
    assert not (tmp_path / "hf/manifest.json").exists()

    for category in MODULE.CATEGORIES:
        cat = MODULE.category_slug(category)
        dev_path = tmp_path / f"data/Krio_Core300_HumanReviewed_v1_ep/CDPK_per_category/{cat}/CDPK_Krio_Core300_HumanReviewed_v1_ep_{cat}_dev.csv"
        test_path = dev_path.with_name(dev_path.name.replace("_dev.csv", "_test.csv"))
        config_path = tmp_path / f"configs/CDPK_Krio_Core300_HumanReviewed_v1_ep_{cat}.yaml"
        assert len(pd.read_csv(dev_path)) == 3
        assert len(pd.read_csv(test_path)) > 0
        config = yaml.safe_load(config_path.read_text())
        assert config["example_rows"] == [0, 1, 2]
        assert config["question_col"] == 2
        assert config["answer_col"] == 10


def test_dry_run_writes_nothing(tmp_path):
    _, kwargs = run_prepare(tmp_path / "first")
    dry_root = tmp_path / "dry"
    kwargs.update(
        final_root=dry_root / "final",
        hf_root=dry_root / "hf",
        data_root=dry_root / "data",
        configs_root=dry_root / "configs",
        dry_run=True,
    )
    MODULE.prepare_language(**kwargs)
    assert not dry_root.exists()


def test_rejects_wrong_machine_baseline(tmp_path):
    canonical, machine, exports = build_inputs(tmp_path)
    bad = pd.read_csv(exports["test"], dtype=str, keep_default_na=False)
    bad.loc[0, "machine_translation_question"] = "Different translation run"
    bad.to_csv(exports["test"], index=False)
    with pytest.raises(MODULE.PreparationError, match="machine question differs"):
        MODULE.prepare_language(
            test_export_path=exports["test"],
            dev_export_path=exports["dev"],
            canonical_english_path=canonical,
            machine_translation_path=machine,
            language_code="kri",
            platform_language_code="KRI",
            language_name="Krio",
            language_key="krio_core300_reviewed_v1_ep",
            slug="Krio_Core300_HumanReviewed_v1_ep",
            translation_model="gemini-3.1-pro",
            final_root=tmp_path / "final",
            hf_root=tmp_path / "hf",
            data_root=tmp_path / "data",
            configs_root=tmp_path / "configs",
            dry_run=True,
        )
