from pathlib import Path

import pytest

from cdpk.benchmark_constants import ROOT
from cdpk.fab_bench_scoring import (
    category_summary,
    gold_items,
    language_summary,
    parse_model_answer,
    score_result_rows,
)


RELEASE = ROOT / "configs/releases/core300-human-reviewed-v1.yaml"


def successful_rows():
    return [
        {
            "benchmark_item_id": row.benchmark_item_id,
            "call_status": "success",
            "output": row.correct_answer,
        }
        for row in gold_items(RELEASE).itertuples(index=False)
    ]


def test_existing_answer_parser_is_used() -> None:
    assert parse_model_answer("A") == "A"
    assert parse_model_answer("Reasoning\n\nD") == "D"
    assert parse_model_answer("not a final letter") is None
    assert parse_model_answer("") is None


def test_complete_correct_run_scores_300_per_language() -> None:
    scored = score_result_rows(successful_rows(), "test-model", RELEASE)
    languages = language_summary(scored)
    categories = category_summary(scored)

    assert len(scored) == 600
    assert set(languages["language_code"]) == {"kri", "swa-tz"}
    assert set(languages["total"]) == {300}
    assert set(languages["correct"]) == {300}
    assert set(languages["coverage"]) == {300}
    assert set(languages["accuracy"]) == {1.0}
    assert categories["total"].sum() == 600


def test_missing_error_and_unparsed_rows_remain_in_denominator() -> None:
    rows = successful_rows()
    missing = rows.pop(0)
    rows[0]["call_status"] = "error"
    rows[0]["output"] = "A"
    rows[1]["output"] = "not parseable"

    scored = score_result_rows(rows, "test-model", RELEASE)
    language = language_summary(scored).set_index("language_code").loc["kri"]

    assert language["total"] == 300
    assert language["coverage"] == 299
    assert language["missing"] == 1
    assert language["errors"] == 1
    assert language["unparsed"] == 1
    assert language["correct"] == 297
    assert missing["benchmark_item_id"] in set(
        scored.loc[~scored["has_result"], "benchmark_item_id"]
    )


def test_duplicate_and_unknown_result_ids_are_rejected() -> None:
    rows = successful_rows()
    with pytest.raises(ValueError, match="duplicate result"):
        score_result_rows([rows[0], rows[0]], "test-model", RELEASE)

    unknown = {
        "benchmark_item_id": "CDPK_CORE_300::unknown::kri::1",
        "call_status": "success",
        "output": "A",
    }
    with pytest.raises(ValueError, match="unknown benchmark items"):
        score_result_rows([unknown], "test-model", RELEASE)
