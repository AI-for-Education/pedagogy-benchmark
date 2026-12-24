"""The multilingual CDPK writer on a tiny hand-made benchmark (no real data needed).

Ported from LLM_benchmark's tests/test_write_results_files.py, with this repo's
column names (question, correct_answer, category, age_group; TokensUsed, Latency,
...) and category names ("General" -> gen-pk).
"""

import json

import pandas as pd
import pytest

from conftest import ROOT, load_script
from cdpk import results_files as rf
from cdpk.benchmark_constants import CACHE_GLOBAL_DIR, CACHE_LOCAL_DIR

wrf = load_script("write_results_files")

QUESTIONS = pd.DataFrame(
    {
        "Source": ["s"] * 6,
        "question": ["ex1", "q1", "q2", "ex2", "ex1", "q4"],
        "answer_a": ["x"] * 6,
        "answer_b": ["y"] * 6,
        "correct_answer": ["A", "A", "B", "A", "A", "B"],
        "category": ["Maths"] * 3 + ["General"] * 3,
        "age_group": ["All", "Primary", "Secondary", "All", "All", "Pre-primary"],
    }
)
# Row 0 of each config is its few-shot example. Config c2's first test item is a copy
# of c1's example ex1, so it is dropped: the benchmark has 3 items (q1, q2, q4).
CONFIG_ROWS = {"c1": [0, 1, 2], "c2": [3, 4, 5]}
MODELS = {"good": "Good", "bad": "Bad", "failed": "Failed", "notrun": "Not run"}
TOKENS = {
    "Latency": [1.0, 3.0],
    "TokensUsed": [10, 12],
    "TokensUsedCompletion": [4, 6],
    "TokensUsedReasoning": [1, 2],
}
# The cache of each test row of each config, as evaluate_model writes it. "bad" has
# no token columns. "failed" has a failed call on q4 (empty resps and tokens).
CACHE = {
    "good": {
        "c1": {"resps": ["A", "B"], "success": [True, True], **TOKENS},
        "c2": {"resps": ["A", "B"], "success": [True, True], **TOKENS},
    },
    "bad": {
        "c1": {"resps": ["A", "I think C"], "success": [True, True]},
        "c2": {"resps": ["B", "A"], "success": [True, True]},
    },
    "failed": {
        "c1": {"resps": ["A", "B"], "success": [True, True], **TOKENS},
        "c2": {
            "resps": ["A", ""],
            "success": [True, False],
            "Latency": [1.0, None],
            "TokensUsed": [10, None],
            "TokensUsedCompletion": [4, None],
            "TokensUsedReasoning": [1, None],
        },
    },
    "unlisted": {
        "c1": {"resps": ["A", "B"], "success": [True, True]},
        "c2": {"resps": ["A", "B"], "success": [True, True]},
    },
}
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
SUBSETS = {
    "subject": {
        "subset_key": "subject",
        "display_name": "Subject",
        "subsets_overlap": False,
        "values": [
            {"value": "gen-pk", "display_name": "Gen PK"},
            {"value": "maths", "display_name": "Maths"},
        ],
    },
    "level": {
        "subset_key": "level",
        "display_name": "Level",
        "subsets_overlap": True,
        "values": [
            {"value": "pre-primary", "display_name": "Pre-primary"},
            {"value": "primary", "display_name": "Primary"},
            {"value": "secondary", "display_name": "Secondary"},
        ],
    },
}


def write_config(path, n_items=3, subsets=("subject", "level"), **metric):
    config = {
        "schema_version": "1.0",
        "metrics": [{**METRIC, **metric}],
        "benchmarks": [
            {
                "benchmark_slug": "TEST",
                "display_name_short": "Test",
                "display_name_long": "Test benchmark",
                "description": "d",
                "items_version": "v1",
                "n_items": n_items,
                "subsets": [SUBSETS[s] for s in subsets],
                "metrics": ["accuracy"],
            }
        ],
    }
    path.write_text(json.dumps(config))
    return config


@pytest.fixture
def env(tmp_path, monkeypatch):
    def fake_load_from_config(questions_config, models_config):
        df = QUESTIONS.iloc[CONFIG_ROWS[questions_config]].reset_index(drop=True)
        return df, {"example_rows": [0]}, MODELS

    for model, configs in CACHE.items():
        for qc, columns in configs.items():
            d = tmp_path / "cache" / qc
            d.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"answers": ["?"] * 2, **columns}).to_csv(
                d / f"resps_{model}.csv", index=False
            )
    write_config(tmp_path / "config.json")
    monkeypatch.setattr(wrf, "load_from_config", fake_load_from_config)
    monkeypatch.setattr(wrf, "CACHE_DIR", tmp_path / "cache")

    cfg = wrf.BenchmarkConfig(
        benchmark_slug="TEST",
        experiment_slug="final-3-items",
        question_configs=("c1", "c2"),
        models_config="m",
    )
    return cfg, tmp_path


def run(cfg, tmp):
    return wrf.write_benchmark(cfg, config_path=tmp / "config.json", out_root=tmp / "results")


def read(tmp, name):
    table = pd.read_csv(tmp / "results" / "TEST" / f"TEST_{name}.csv", keep_default_na=False)
    return table.set_index(["model_slug", "subset_key", "subset_value"])


def test_writes_the_three_files_that_pass_the_check(env):
    cfg, tmp = env
    paths = run(cfg, tmp)
    assert [p.name for p in paths] == [
        "TEST_metadata.json",
        "TEST_metric_data.csv",
        "TEST_response_data.csv",
    ]
    metadata = json.loads(paths[0].read_text())
    assert metadata["experiments"] == [{"experiment_slug": "final-3-items"}]
    assert metadata["metrics"] == [METRIC]
    config = rf.load_results_config(tmp / "config.json")
    errors, warnings = rf.check_result_files(config, "TEST", tmp / "results" / "TEST")
    assert errors == [] and warnings == []


def test_accuracy_counts_bad_format_and_failed_calls_as_wrong(env, capsys):
    cfg, tmp = env
    run(cfg, tmp)
    m = read(tmp, "metric_data")
    assert m.loc[("good", "", ""), "metric_value"] == 100.0
    # bad: q1 right, q2 unparseable (null, counts as wrong), q4 wrong; full precision
    assert m.loc[("bad", "", ""), "metric_value"] == pytest.approx(100 / 3, abs=1e-12)
    assert m.loc[("bad", "", ""), "n_items_counted"] == 3
    assert m.loc[("bad", "", ""), "n_items_null"] == 1
    # failed: q1, q2 right, q4 failed call (null, counts as wrong)
    assert m.loc[("failed", "", ""), "metric_value"] == pytest.approx(200 / 3)
    assert m.loc[("failed", "", ""), "n_items_null"] == 1
    # subjects are slugs ("General" -> gen-pk); q1 is primary, q2 secondary, q4
    # pre-primary (none overlap)
    assert m.loc[("bad", "subject", "maths"), "metric_value"] == 50.0
    assert m.loc[("bad", "subject", "gen-pk"), "metric_value"] == 0.0
    assert m.loc[("bad", "level", "primary"), "metric_value"] == 100.0
    assert m.loc[("bad", "level", "secondary"), "metric_value"] == 0.0
    assert m.loc[("bad", "level", "pre-primary"), "metric_value"] == 0.0
    assert set(m.index.get_level_values(0)) == {"good", "bad", "failed"}
    out = capsys.readouterr().out
    assert "in m.yaml but not in the cache: notrun" in out
    assert "in the cache but not in m.yaml (left out): unlisted" in out


def test_response_data_from_the_cache(env):
    cfg, tmp = env
    run(cfg, tmp)
    r = read(tmp, "response_data")
    good = pd.to_numeric(r.loc[("good", "", "")].iloc[2:])
    # q1, q2 from c1 rows 0-1 and q4 from c2 row 1: TokensUsed/Completion/Reasoning
    # 10/4/1, 12/6/2, 12/6/2; input = TokensUsed - TokensUsedCompletion
    assert good.n_items == 3 and good.n_call_errors == 0
    assert good.input_tokens_total == 18 and good.input_tokens_mean == 6.0
    assert good.output_tokens_total == 16 and good.reasoning_tokens_total == 5
    assert good.answer_tokens_total == 11
    assert good.latency_s_total == 7.0 and good.latency_s_median == 3.0
    # failed: the failed call has no tokens, so totals are over q1 and q2 only
    failed = pd.to_numeric(r.loc[("failed", "", "")].iloc[2:])
    assert failed.n_call_errors == 1 and failed.input_tokens_total == 12
    assert failed.input_tokens_mean == 6.0
    assert r.loc[("failed", "level", "pre-primary"), "n_call_errors"] == 1
    # a cache file without token columns: empty, not 0
    assert r.loc[("bad", "", ""), "input_tokens_total"] == ""
    assert r.loc[("bad", "", ""), "latency_s_total"] == ""
    # retries are not recorded
    assert (r["n_items_retried"] == "").all()


def test_config_subsets_choose_the_rows(env):
    cfg, tmp = env
    write_config(tmp / "config.json", subsets=("level",))
    run(cfg, tmp)
    assert set(read(tmp, "metric_data").index.get_level_values(1)) == {"", "level"}
    write_config(tmp / "config.json", subsets=())
    run(cfg, tmp)
    assert set(read(tmp, "metric_data").index.get_level_values(1)) == {""}


def test_nulls_left_out_when_the_config_says_so(env):
    cfg, tmp = env
    write_config(tmp / "config.json", null_values_included=False)
    run(cfg, tmp)
    m = read(tmp, "metric_data")
    assert m.loc[("bad", "", ""), "metric_value"] == 50.0
    assert m.loc[("bad", "", ""), "n_items_counted"] == 2


def test_unexpected_item_count_stops(env):
    cfg, tmp = env
    write_config(tmp / "config.json", n_items=4)
    with pytest.raises(ValueError, match="3 items in the data, n_items is 4"):
        run(cfg, tmp)


def test_model_with_a_partial_cache_is_left_out(env, capsys):
    cfg, tmp = env
    (tmp / "cache" / "c2" / "resps_good.csv").unlink()
    run(cfg, tmp)
    assert "good" not in read(tmp, "metric_data").index.get_level_values(0)
    assert "good" not in read(tmp, "response_data").index.get_level_values(0)
    assert "WARNING: good left out, no cache file for c2" in capsys.readouterr().out


def test_cache_with_the_wrong_row_count_is_an_error(env):
    cfg, tmp = env
    pd.DataFrame({"answers": ["?"], "resps": ["A"]}).to_csv(
        tmp / "cache" / "c2" / "resps_good.csv", index=False
    )
    with pytest.raises(ValueError, match="c2 cache has 1 rows, expected 2"):
        run(cfg, tmp)


def test_unknown_category_is_an_error(env, monkeypatch):
    cfg, tmp = env
    questions = QUESTIONS.assign(category=["Maths"] * 3 + ["Music"] * 3)
    monkeypatch.setattr(
        wrf,
        "load_from_config",
        lambda qc, mc: (questions.iloc[CONFIG_ROWS[qc]].reset_index(drop=True), {"example_rows": [0]}, MODELS),
    )
    with pytest.raises(ValueError, match="'Music' is not in SUBJECT_SLUGS"):
        run(cfg, tmp)


def test_subject_slugs():
    assert wrf.subject_slug("Creative arts") == "creative-arts"
    assert wrf.subject_slug(" General ") == "gen-pk"
    assert wrf.subject_slug("Social studies") == "social-studies"


def test_level_rules_match_cdpk_en():
    assert wrf.is_primary("Primary") and wrf.is_primary("All")
    assert wrf.is_primary("Pre-primary, Primary")
    assert not wrf.is_primary("Pre-primary") and not wrf.is_primary(None)
    assert wrf.is_secondary("Primary, Secondary") and not wrf.is_secondary("Primary")
    assert wrf.is_pre_primary("Pre-primary, Primary") and wrf.is_pre_primary("All")
    assert not wrf.is_pre_primary("Primary")


# ---------------------------------------------------------- the repo's real setup


def test_reads_the_shared_cache_only():
    assert wrf.CACHE_DIR == CACHE_GLOBAL_DIR
    assert wrf.CACHE_DIR != CACHE_LOCAL_DIR


def test_benchmarks_match_the_results_config():
    config = rf.load_results_config(ROOT / "results_config.json")
    assert [b["benchmark_slug"] for b in config["benchmarks"]] == list(wrf.BENCHMARKS)
    assert "CDPK-en" not in wrf.BENCHMARKS  # published from LLM_benchmark for now
    for benchmark in config["benchmarks"]:
        subjects = next(s for s in benchmark["subsets"] if s["subset_key"] == "subject")
        assert {v["value"] for v in subjects["values"]} == set(wrf.SUBJECT_SLUGS.values())
        levels = next(s for s in benchmark["subsets"] if s["subset_key"] == "level")
        assert [v["value"] for v in levels["values"]] == list(wrf.LEVELS)


@pytest.mark.parametrize("cfg", wrf.BENCHMARKS.values(), ids=list(wrf.BENCHMARKS))
def test_each_language_has_valid_slugs_and_question_configs(cfg):
    assert rf.SLUG_PATTERN.match(cfg.benchmark_slug)
    assert rf.SLUG_PATTERN.match(cfg.experiment_slug)
    assert len(cfg.question_configs) == 7
    for qc in cfg.question_configs:
        assert "_ep_" in qc
        assert (ROOT / "configs" / "questions" / f"{qc}.yaml").is_file(), qc
    assert (ROOT / "configs" / "models" / f"{cfg.models_config}.yaml").is_file()
