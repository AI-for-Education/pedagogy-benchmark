"""src/cdpk/results_files.py on tiny hand-made item rows (no real data needed)."""

import json

import pandas as pd
import pytest

from cdpk import results_files as rf

METRIC = {
    "metric_slug": "accuracy",
    "display_name": "Accuracy",
    "description": "d",
    "unit": "%",
    "is_higher_better": True,
    "aggregation_type": "mean",
    "null_values_included": True,
    "null_meaning": "wrong",
    "value_range": [0, 100],
    "displayed_decimal_places": 2,
    "ci_level": None,
    "ci_method": None,
}
BENCHMARK = {
    "benchmark_slug": "TEST",
    "display_name_short": "Test",
    "display_name_long": "Test benchmark",
    "description": "d",
    "items_version": "v1",
    "n_items": 3,
    "subsets": [
        {
            "subset_key": "level",
            "display_name": "Level",
            "subsets_overlap": True,
            "values": [
                {"value": "primary", "display_name": "Primary"},
                {"value": "secondary", "display_name": "Secondary"},
            ],
        }
    ],
    "metrics": ["accuracy"],
}


def make_config(metric=None, benchmark=None):
    return {
        "schema_version": "1.0",
        "metrics": [{**METRIC, **(metric or {})}],
        "benchmarks": [{**BENCHMARK, **(benchmark or {})}],
    }


def make_items():
    """Model a: 2 right, 1 null (failed call); model b: all right."""
    return pd.DataFrame(
        {
            "experiment_slug": "exp",
            "model_slug": ["a", "a", "a", "b", "b", "b"],
            "item_id": ["i1", "i2", "i3"] * 2,
            "subset:level": ["primary", "primary|secondary", "secondary"] * 2,
            "call_failed": [False, False, True, False, False, False],
            "value:accuracy": [100.0, 100.0, None, 100.0, 100.0, 100.0],
            "input_tokens": [10, 10, None, 10, 10, 10],
            "output_tokens": [5, 5, None, 5, 5, 5],
            "reasoning_tokens": [2, 2, None, 0, 0, 0],
            "latency_s": [1.0, 3.0, None, 1.0, 1.0, 1.0],
        }
    )


def write(tmp_path, config=None, items=None, null_value=0.0):
    config = config or make_config()
    return rf.write_results_files(
        config,
        "TEST",
        make_items() if items is None else items,
        tmp_path / "TEST",
        null_value_by_metric={"accuracy": null_value},
    )


def test_metric_row_nulls_included_or_left_out():
    rows = make_items().query("model_slug == 'a'")
    included = rf.metric_row(METRIC, rows, null_value=0.0)
    assert included == {
        "metric_value": pytest.approx(200 / 3),
        "n_items_counted": 3,
        "n_items_null": 1,
    }
    left_out = rf.metric_row({**METRIC, "null_values_included": False}, rows)
    assert left_out["metric_value"] == 100.0 and left_out["n_items_counted"] == 2
    with pytest.raises(ValueError, match="no value is given for nulls"):
        rf.metric_row(METRIC, rows)


def test_writes_the_three_files_in_the_schema(tmp_path):
    paths = write(tmp_path)
    assert [p.name for p in paths] == [
        "TEST_metadata.json",
        "TEST_metric_data.csv",
        "TEST_response_data.csv",
    ]
    metadata = json.loads(paths[0].read_text())
    assert metadata["metrics"] == [METRIC]
    assert metadata["experiments"] == [{"experiment_slug": "exp"}]
    # the benchmark's config entry copied as is, with full metric definitions
    assert {k: v for k, v in metadata.items() if k not in ("metrics", "experiments")} == {
        "schema_version": "1.0",
        **{k: v for k, v in BENCHMARK.items() if k != "metrics"},
    }

    metric_data = pd.read_csv(paths[1], keep_default_na=False)
    assert list(metric_data.columns) == rf.METRIC_COLUMNS
    # overall first, then each level; an overlapping item counts in both levels
    assert list(zip(metric_data.subset_value, metric_data.model_slug)) == [
        ("", "a"), ("", "b"), ("primary", "a"), ("primary", "b"),
        ("secondary", "a"), ("secondary", "b"),
    ]
    assert metric_data.benchmark_metric_slug.unique().tolist() == ["TEST-accuracy"]
    a_secondary = metric_data.query("model_slug == 'a' and subset_value == 'secondary'")
    assert a_secondary.metric_value.item() == 50.0
    assert a_secondary.n_items_null.item() == 1

    response_data = pd.read_csv(paths[2], keep_default_na=False)
    assert list(response_data.columns) == rf.RESPONSE_COLUMNS
    a = response_data.query("model_slug == 'a' and subset_key == ''").iloc[0]
    assert a.n_items == 3 and a.n_call_errors == 1
    assert a.input_tokens_total == 20 and a.answer_tokens_total == 6
    assert a.output_tokens_mean == 5.0 and a.latency_s_median == 2.0
    assert a.n_items_retried == "" and a.n_retries_total == ""  # not recorded

    assert rf.check_result_files(make_config(), "TEST", tmp_path / "TEST") == ([], [])


def test_wrong_item_count_and_unknown_subset_value_raise(tmp_path):
    with pytest.raises(ValueError, match="n_items is 4"):
        write(tmp_path, config=make_config(benchmark={"n_items": 4}))
    items = make_items()
    items.loc[0, "subset:level"] = "tertiary"
    with pytest.raises(ValueError, match="tertiary"):
        write(tmp_path, items=items)


def test_bad_slug_in_the_config_is_refused(tmp_path):
    config = make_config(benchmark={"benchmark_slug": "TEST_en"})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="bad slugs"):
        rf.load_results_config(path)


def test_check_catches_broken_files(tmp_path):
    write(tmp_path)
    folder = tmp_path / "TEST"
    metric_path = folder / "TEST_metric_data.csv"
    table = pd.read_csv(metric_path, keep_default_na=False)
    table.loc[0, "subset_value"] = "tertiary"
    table.to_csv(metric_path, index=False)
    errors, _ = rf.check_result_files(make_config(), "TEST", folder)
    assert any("subset_key/subset_value not in the metadata" in e for e in errors)

    table.drop(columns="n_items_null").to_csv(metric_path, index=False)
    errors, _ = rf.check_result_files(make_config(), "TEST", folder)
    assert any("columns" in e for e in errors)

    metric_path.unlink()
    errors, _ = rf.check_result_files(make_config(), "TEST", folder)
    assert errors == [f"TEST: missing TEST_metric_data.csv in {folder}"]


def test_check_warns_on_negative_answer_tokens_and_stale_metadata(tmp_path):
    items = make_items()
    # model b: more reasoning than output (the Gemini case)
    items.loc[items.model_slug == "b", "reasoning_tokens"] = 9
    write(tmp_path, items=items)
    errors, warnings = rf.check_result_files(
        make_config(benchmark={"description": "edited"}), "TEST", tmp_path / "TEST"
    )
    assert errors == []
    assert any("negative answer_tokens_total" in w for w in warnings)
    assert any("differs from the results config" in w for w in warnings)
