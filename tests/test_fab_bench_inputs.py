from pathlib import Path

import pandas as pd
import yaml
from fab_benchmark_runner import check_inputs_file, read_inputs

from cdpk.benchmark_answers import gen_prompt
from cdpk.benchmark_constants import ROOT
from cdpk.fab_bench_inputs import (
    build_inputs,
    format_question,
    load_release,
    write_benchmark_inputs,
)


RELEASE = ROOT / "configs/releases/core300-human-reviewed-v1.yaml"


def by_language(items):
    grouped = {}
    for item in items:
        _, _, language, question_id = item.benchmark_item_id.split("::", 3)
        grouped.setdefault(language, {})[question_id] = item
    return grouped


def test_reviewed_release_builds_300_inputs_per_language() -> None:
    items = build_inputs(RELEASE)
    grouped = by_language(items)

    assert len(items) == 600
    assert set(grouped) == {"kri", "swa-tz"}
    assert all(len(language_items) == 300 for language_items in grouped.values())
    assert set(grouped["kri"]) == set(grouped["swa-tz"])
    assert all(item.system_prompt is None and not item.images for item in items)


def test_prompts_use_three_examples_from_the_question_category() -> None:
    release = load_release(RELEASE)
    items = by_language(build_inputs(RELEASE))

    for language in release.languages:
        dev = pd.read_csv(language.dev_path, dtype=str, keep_default_na=False)
        test = pd.read_csv(language.test_path, dtype=str, keep_default_na=False)
        for _, question in test.iterrows():
            prompt = items[language.code][question["question_id"]].prompt
            matching = dev.loc[dev["category"].eq(question["category"])]
            nonmatching = dev.loc[~dev["category"].eq(question["category"])]

            assert len(matching) == 3
            assert all(text in prompt for text in matching["question"])
            assert all(text not in prompt for text in nonmatching["question"])
            assert question["question"] in prompt
            assert (
                f"{format_question(question)}\n{question['correct_answer']}" not in prompt
            )


def test_generated_file_passes_fab_bench_checks(tmp_path: Path) -> None:
    destination = tmp_path / "inputs.jsonl"
    write_benchmark_inputs(RELEASE, destination)

    check = check_inputs_file(destination)
    assert check.items == 600
    assert check.image_files == check.image_uses == 0
    assert check.problems == ()
    assert len(read_inputs(destination)) == 600


def test_native_prompts_match_the_current_reviewed_legacy_prompts() -> None:
    language_keys = {
        "kri": "krio_core300_reviewed_v1_ep",
        "swa-tz": "swahili_tz_core300_reviewed_v1_ep",
    }
    release = load_release(RELEASE)
    native = by_language(build_inputs(RELEASE))

    for language in release.languages:
        # The legacy loader uses pandas' default NA handling for empty E-G choices.
        dev = pd.read_csv(language.dev_path)
        test = pd.read_csv(language.test_path)
        for category, questions in test.groupby("category", sort=False):
            examples = dev.loc[dev["category"].eq(category)]
            combined = pd.concat([examples, questions], ignore_index=True)
            for row_number, question in enumerate(
                questions.itertuples(index=False), start=3
            ):
                legacy = gen_prompt(
                    combined,
                    example_rows=[0, 1, 2],
                    question_row=row_number,
                    question_col=2,
                    choice_cols=list(range(3, 10)),
                    choices=list("ABCDEFG"),
                    answer_col=10,
                    language=language_keys[language.code],
                )
                assert native[language.code][str(question.question_id)].prompt == legacy


def test_machine_translated_release_uses_the_same_adapter(tmp_path: Path) -> None:
    payload = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))
    payload["benchmark_version"] = "core300-machine-translated-test-v1"
    for details in payload["languages"].values():
        details["provenance"] = "machine-translated"
    manifest = tmp_path / "machine-release.yaml"
    manifest.write_text(yaml.safe_dump(payload), encoding="utf-8")

    items = build_inputs(manifest)
    assert len(items) == 600
    assert all(
        "::core300-machine-translated-test-v1::" in item.benchmark_item_id
        for item in items
    )
