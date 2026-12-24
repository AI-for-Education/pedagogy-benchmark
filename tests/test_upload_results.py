"""upload_results.py with a fake bucket (no network)."""

import datetime as dt
import json

import pandas as pd
import pytest

from conftest import load_script

from cdpk import results_files as rf

urf = load_script("upload_results")

METRIC = {
    "metric_slug": "accuracy",
    "display_name": "Accuracy",
    "description": "d",
    "unit": "%",
    "is_higher_better": True,
    "aggregation_type": "mean",
    "null_values_included": False,
    "null_meaning": "left out",
    "value_range": [0, 100],
    "displayed_decimal_places": 2,
    "ci_level": None,
    "ci_method": None,
}
SLUGS = ("CDPK-ar", "CDPK-sw")


class FakeBlob:
    def __init__(self, bucket, name):
        self.bucket, self.name = bucket, name

    def exists(self):
        return self.name in self.bucket.objects

    def upload_from_filename(self, path, content_type):
        self.bucket.objects[self.name] = (open(path).read(), content_type)


class FakeBucket:
    name = "fab-benchmarks-hub"

    def __init__(self):
        self.objects = {}

    def blob(self, name):
        return FakeBlob(self, name)


@pytest.fixture
def results(tmp_path):
    """A config with two benchmarks and their valid files under tmp_path/<slug>/."""
    config = {
        "schema_version": "1.0",
        "metrics": [METRIC],
        "benchmarks": [
            {
                "benchmark_slug": slug,
                "display_name_short": slug,
                "display_name_long": slug,
                "description": "d",
                "items_version": "v1",
                "n_items": 2,
                "subsets": [],
                "metrics": ["accuracy"],
            }
            for slug in SLUGS
        ],
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    items = pd.DataFrame(
        {
            "experiment_slug": "exp",
            "model_slug": "m",
            "item_id": ["i1", "i2"],
            "call_failed": False,
            "value:accuracy": [100.0, 0.0],
        }
    )
    for slug in SLUGS:
        rf.write_results_files(config, slug, items, tmp_path / slug)
    return tmp_path


def args(tmp, *extra):
    return ["--config", str(tmp / "config.json"), "--results-dir", str(tmp), *extra]


def plan(tmp, date="2026-12-24", bucket_folder=urf.BUCKET_FOLDER):
    return urf.planned_uploads(SLUGS, tmp, date, bucket_folder)


def test_objects_go_to_a_dated_folder_per_benchmark(results):
    names = [name for _, name, _ in plan(results)]
    assert names[:3] == [
        "benchmarks/CDPK-ar/dt=2026-12-24/CDPK-ar_metadata.json",
        "benchmarks/CDPK-ar/dt=2026-12-24/CDPK-ar_metric_data.csv",
        "benchmarks/CDPK-ar/dt=2026-12-24/CDPK-ar_response_data.csv",
    ]
    assert len(names) == 6
    assert [t for _, _, t in plan(results)][:3] == ["application/json", "text/csv", "text/csv"]


def test_bucket_folder_sets_the_path_inside_the_bucket(results):
    names = [n for _, n, _ in plan(results, bucket_folder="/tmp-test/benchmarks/")]
    assert names[0] == "tmp-test/benchmarks/CDPK-ar/dt=2026-12-24/CDPK-ar_metadata.json"
    names = [n for _, n, _ in plan(results, bucket_folder="")]
    assert names[0] == "CDPK-ar/dt=2026-12-24/CDPK-ar_metadata.json"


def test_a_file_that_fails_the_check_stops_before_any_upload(results, monkeypatch, capsys):
    (results / "CDPK-sw" / "CDPK-sw_response_data.csv").unlink()
    uploaded = []
    monkeypatch.setattr(urf, "upload", lambda uploads, bucket: uploaded.extend(uploads))
    with pytest.raises(SystemExit, match="Nothing uploaded"):
        urf.main(args(results))
    assert uploaded == []
    assert "ERROR: CDPK-sw: missing CDPK-sw_response_data.csv" in capsys.readouterr().out


def test_second_upload_same_day_overwrites_with_a_warning(results, capsys):
    bucket = FakeBucket()
    assert urf.upload(plan(results), bucket) == []
    assert "WARNING" not in capsys.readouterr().out
    content, content_type = bucket.objects[
        "benchmarks/CDPK-sw/dt=2026-12-24/CDPK-sw_metric_data.csv"
    ]
    assert content_type == "text/csv" and content.startswith("benchmark_slug,")

    overwritten = urf.upload(plan(results), bucket)
    assert len(overwritten) == 6
    assert "WARNING: overwriting gs://fab-benchmarks-hub/benchmarks/CDPK-ar" in (
        capsys.readouterr().out
    )
    # another day is a new folder: nothing overwritten
    assert urf.upload(plan(results, "2026-12-25"), bucket) == []
    assert len(bucket.objects) == 12


def test_dry_run_checks_and_uploads_nothing(results, capsys):
    urf.main(args(results, "--dry-run", "--benchmark", "CDPK-sw", "--date", "2026-12-24"))
    out = capsys.readouterr().out
    assert "gs://fab-benchmarks-hub/benchmarks/CDPK-sw/dt=2026-12-24/" in out
    assert "CDPK-ar" not in out
    assert "dry run: checks passed, 3 files" in out


def test_unknown_benchmark_is_refused(results):
    with pytest.raises(SystemExit):
        urf.main(args(results, "--dry-run", "--benchmark", "LK-en"))


def test_default_date_is_today_in_utc(results, capsys):
    urf.main(args(results, "--dry-run"))
    today_utc = dt.datetime.now(dt.timezone.utc).date().isoformat()
    assert f"dt={today_utc}" in capsys.readouterr().out
