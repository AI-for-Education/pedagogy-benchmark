"""
Write and check a benchmark's result files in the results schema v1.0.

The schema is defined in docs/results_schema.md of fab-benchmarks-configs (branch
tmp/results-schema). This module is this repo's own implementation of it: it imports
nothing from any other repo. LLM_benchmark (src/results_files.py) holds the same code;
keep the two in step until the repos are merged.

From the hand-written results_config.json (repo root) and one row per (experiment,
model, item), write_results_files writes the three files of one benchmark:

    <outdir>/<benchmark_slug>_metadata.json
    <outdir>/<benchmark_slug>_metric_data.csv
    <outdir>/<benchmark_slug>_response_data.csv

Item rows (a DataFrame, section 3.2 of the schema), built by the benchmark's script
(scripts/write_results_files.py):

    experiment_slug, model_slug, item_id
    subset:<subset_key>        the item's value slug(s), SUBSET_VALUE_SEPARATOR-joined
                               when the subset's values overlap
    call_failed                bool: the final API call failed
    value:<metric_slug>        the item's value (mean and sum metrics), NaN = null
    numerator:<metric_slug>,   the item's numerator and denominator (ratio_of_sums
    denominator:<metric_slug>  metrics), NaN = null
    retry_count, input_tokens, output_tokens, reasoning_tokens, latency_s
                               optional; output_tokens includes reasoning_tokens

What a null item counts as, when a metric has null_values_included, is passed in
`null_value_by_metric` (the metric's null_meaning says which value).

check_result_files checks written files against the schema before
scripts/upload_results.py uploads them.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path

import pandas as pd

SCHEMA_VERSION = "1.0"
# Joins the values of one item for a subset whose values overlap.
SUBSET_VALUE_SEPARATOR = "|"
# Letters, digits, '-' and '.'; '_' is the separator in file names.
SLUG_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]*$")
FILE_SUFFIXES = ("_metadata.json", "_metric_data.csv", "_response_data.csv")

KEY_COLUMNS = [
    "benchmark_slug",
    "experiment_slug",
    "model_slug",
    "subset_key",
    "subset_value",
]
METRIC_COLUMNS = [
    *KEY_COLUMNS,
    "metric_slug",
    "benchmark_metric_slug",
    "metric_value",
    "metric_stderr",
    "metric_ci_low",
    "metric_ci_high",
    "n_items_counted",
    "n_items_null",
]
TOKEN_FIELDS = ("input_tokens", "answer_tokens", "reasoning_tokens", "output_tokens")
RESPONSE_COLUMNS = [
    *KEY_COLUMNS,
    "n_items",
    "n_call_errors",
    "n_items_retried",
    "n_retries_total",
    *(f"{field}_{stat}" for field in TOKEN_FIELDS for stat in ("total", "mean")),
    "latency_s_total",
    "latency_s_median",
]
INTEGER_COLUMNS = (
    "n_items_counted",
    "n_items_null",
    "n_items",
    "n_call_errors",
    "n_items_retried",
    "n_retries_total",
    *(f"{field}_total" for field in TOKEN_FIELDS),
)


def load_results_config(config_path: Path) -> dict:
    """Read a results_config.json and check it (the checks that need no data).

    Raises ValueError on a duplicate or malformed slug (benchmark, metric or subset
    value), or a benchmark naming a metric that is not defined.
    """
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    metric_slugs = [metric["metric_slug"] for metric in config["metrics"]]
    benchmark_slugs = [benchmark["benchmark_slug"] for benchmark in config["benchmarks"]]
    for slugs in (metric_slugs, benchmark_slugs):
        if len(set(slugs)) != len(slugs):
            raise ValueError(f"{config_path.name}: duplicate slug in {slugs}")
    subset_slugs = [
        value["value"]
        for benchmark in config["benchmarks"]
        for subset in benchmark["subsets"]
        for value in subset["values"]
    ]
    bad_slugs = [
        s for s in metric_slugs + benchmark_slugs + subset_slugs if not SLUG_PATTERN.match(s)
    ]
    if bad_slugs:
        raise ValueError(f"{config_path.name}: bad slugs {bad_slugs}")
    for benchmark in config["benchmarks"]:
        unknown = set(benchmark["metrics"]) - set(metric_slugs)
        if unknown:
            raise ValueError(
                f"{config_path.name}: {benchmark['benchmark_slug']} uses undefined "
                f"metrics {sorted(unknown)}"
            )
    return config


def get_benchmark(config: dict, benchmark_slug: str) -> dict:
    """The config entry of one benchmark; ValueError if there is none."""
    for benchmark in config["benchmarks"]:
        if benchmark["benchmark_slug"] == benchmark_slug:
            return benchmark
    raise ValueError(f"results config has no benchmark '{benchmark_slug}'")


def check_data(benchmark: dict, items: pd.DataFrame) -> None:
    """Check the item rows against the benchmark's config entry.

    Raises ValueError when an experiment does not have n_items items, or an item has
    a subset value that is not in the config.
    """
    slug = benchmark["benchmark_slug"]
    for experiment_slug, rows in items.groupby("experiment_slug"):
        n_items = rows["item_id"].nunique()
        if n_items != benchmark["n_items"]:
            raise ValueError(
                f"{slug} {experiment_slug}: {n_items} items in the data, "
                f"n_items is {benchmark['n_items']}"
            )
    for subset in benchmark["subsets"]:
        allowed = {value["value"] for value in subset["values"]}
        found = {
            value
            for cell in items[f"subset:{subset['subset_key']}"].dropna()
            for value in str(cell).split(SUBSET_VALUE_SEPARATOR)
            if value
        }
        if found - allowed:
            raise ValueError(
                f"{slug}: subset values not in the config: {sorted(found - allowed)}"
            )


def subset_blocks(benchmark: dict, items: pd.DataFrame) -> Iterator[tuple[str, str, pd.Series]]:
    """(subset_key, subset_value, mask of the items in it): the overall block first,
    then each subset value in config order. Values with no item are skipped."""
    yield "", "", pd.Series(True, index=items.index)
    for subset in benchmark["subsets"]:
        item_values = (
            items[f"subset:{subset['subset_key']}"]
            .fillna("")
            .astype(str)
            .str.split(SUBSET_VALUE_SEPARATOR)
        )
        for value in subset["values"]:
            mask = item_values.apply(lambda values, v=value["value"]: v in values)
            if mask.any():
                yield subset["subset_key"], value["value"], mask


def metric_row(metric: dict, rows: pd.DataFrame, null_value: float | None = None) -> dict | None:
    """metric_value, n_items_counted and n_items_null of one block (section 6.2).

    `null_value` is what a null item counts as when the metric's
    null_values_included is true; it is required then. Returns None when no item
    counts.
    """
    slug = metric["metric_slug"]
    aggregation_type = metric["aggregation_type"]
    if aggregation_type == "ratio_of_sums":
        numerators = pd.to_numeric(rows[f"numerator:{slug}"], errors="coerce")
        denominators = pd.to_numeric(rows[f"denominator:{slug}"], errors="coerce")
        is_null = numerators.isna() | denominators.isna()
    else:
        item_values = pd.to_numeric(rows[f"value:{slug}"], errors="coerce")
        is_null = item_values.isna()
    n_null = int(is_null.sum())
    n_counted = len(rows) if metric["null_values_included"] else len(rows) - n_null
    if n_counted == 0:
        return None
    if aggregation_type == "ratio_of_sums":
        if metric["null_values_included"] and n_null:
            raise ValueError(f"{slug}: null items in a ratio_of_sums metric that counts them")
        metric_value = numerators[~is_null].sum() / denominators[~is_null].sum() * 100
    else:
        if metric["null_values_included"]:
            if n_null and null_value is None:
                raise ValueError(
                    f"{slug}: null_values_included is true but no value is given for nulls"
                )
            counted_values = item_values.fillna(null_value) if n_null else item_values
        else:
            counted_values = item_values.dropna()
        if aggregation_type == "mean":
            metric_value = counted_values.mean()
        elif aggregation_type == "sum":
            metric_value = counted_values.sum()
        else:
            raise ValueError(f"{slug}: unknown aggregation_type {aggregation_type}")
    return {
        "metric_value": float(metric_value),
        "n_items_counted": n_counted,
        "n_items_null": n_null,
    }


def response_row(rows: pd.DataFrame) -> dict:
    """The response_data columns of one block (sections 5.5 and 6.3).

    Totals and means are over the items that have a value, and empty when none has
    one. answer_tokens is output_tokens - reasoning_tokens.
    """

    def recorded(column: str) -> pd.Series:
        if column not in rows:
            return pd.Series(float("nan"), index=rows.index)
        return pd.to_numeric(rows[column], errors="coerce")

    tokens = {field: recorded(field) for field in TOKEN_FIELDS if field != "answer_tokens"}
    tokens["answer_tokens"] = tokens["output_tokens"] - tokens["reasoning_tokens"]
    retries = recorded("retry_count").dropna()
    latency = recorded("latency_s").dropna()
    row = {
        "n_items": len(rows),
        "n_call_errors": int(rows["call_failed"].astype(bool).sum()),
        "n_items_retried": int((retries > 0).sum()) if len(retries) else None,
        "n_retries_total": retries.sum() if len(retries) else None,
        "latency_s_total": latency.sum() if len(latency) else None,
        "latency_s_median": latency.median() if len(latency) else None,
    }
    for field in TOKEN_FIELDS:
        values = tokens[field].dropna()
        row[f"{field}_total"] = values.sum() if len(values) else None
        row[f"{field}_mean"] = values.mean() if len(values) else None
    return row


def aggregate(
    config: dict,
    benchmark: dict,
    items: pd.DataFrame,
    null_value_by_metric: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(metric_data, response_data) of one benchmark, in the schema's row order:
    per experiment, the overall block then each subset value, models sorted."""
    benchmark_slug = benchmark["benchmark_slug"]
    metrics = [m for m in config["metrics"] if m["metric_slug"] in benchmark["metrics"]]
    metric_rows, response_rows = [], []
    for experiment_slug in sorted(items["experiment_slug"].unique()):
        experiment_items = items[items["experiment_slug"] == experiment_slug]
        for subset_key, subset_value, mask in subset_blocks(benchmark, experiment_items):
            for model_slug, rows in experiment_items[mask].groupby("model_slug", sort=True):
                keys = {
                    "benchmark_slug": benchmark_slug,
                    "experiment_slug": experiment_slug,
                    "model_slug": model_slug,
                    "subset_key": subset_key,
                    "subset_value": subset_value,
                }
                response_rows.append({**keys, **response_row(rows)})
                for metric in metrics:
                    metric_slug = metric["metric_slug"]
                    null_value = (null_value_by_metric or {}).get(metric_slug)
                    values = metric_row(metric, rows, null_value)
                    if values is not None:
                        metric_rows.append(
                            {
                                **keys,
                                "metric_slug": metric_slug,
                                "benchmark_metric_slug": f"{benchmark_slug}-{metric_slug}",
                                **values,
                            }
                        )
    return pd.DataFrame(metric_rows), pd.DataFrame(response_rows)


def write_results_files(
    config: dict,
    benchmark_slug: str,
    items: pd.DataFrame,
    outdir: Path,
    null_value_by_metric: Mapping[str, float] | None = None,
) -> list[Path]:
    """Check the item rows, aggregate them, then write the three files of one
    benchmark to `outdir` (write_aggregated_files). Returns the written paths."""
    benchmark = get_benchmark(config, benchmark_slug)
    check_data(benchmark, items)
    metric_data, response_data = aggregate(config, benchmark, items, null_value_by_metric)
    return write_aggregated_files(config, benchmark_slug, metric_data, response_data, outdir)


def write_aggregated_files(
    config: dict,
    benchmark_slug: str,
    metric_data: pd.DataFrame,
    response_data: pd.DataFrame,
    outdir: Path,
) -> list[Path]:
    """Write the three files of one benchmark from rows that are already aggregated.

    The rows are put in the schema's columns (a missing column is left empty). The
    metadata is the benchmark's config entry, with its metrics' full definitions and
    the experiments found in the rows. Returns the written paths.
    """
    metric_data = metric_data.reindex(columns=METRIC_COLUMNS)
    response_data = response_data.reindex(columns=RESPONSE_COLUMNS)
    for data in (metric_data, response_data):
        for column in INTEGER_COLUMNS:
            if column in data:
                data[column] = pd.to_numeric(data[column]).round().astype("Int64")
    metadata = benchmark_metadata(
        config, benchmark_slug, sorted(response_data["experiment_slug"].unique())
    )
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    metadata_path, metric_data_path, response_data_path = (
        outdir / f"{benchmark_slug}{suffix}" for suffix in FILE_SUFFIXES
    )
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    metric_data.to_csv(metric_data_path, index=False)
    response_data.to_csv(response_data_path, index=False)
    return [metadata_path, metric_data_path, response_data_path]


def benchmark_metadata(config: dict, benchmark_slug: str, experiment_slugs: list[str]) -> dict:
    """The metadata of one benchmark: its config entry, its metrics' full
    definitions and the given experiments."""
    benchmark = get_benchmark(config, benchmark_slug)
    return {
        "schema_version": config["schema_version"],
        **{k: v for k, v in benchmark.items() if k != "metrics"},
        "metrics": [m for m in config["metrics"] if m["metric_slug"] in benchmark["metrics"]],
        "experiments": [{"experiment_slug": e} for e in experiment_slugs],
    }


def check_result_files(
    config: dict, benchmark_slug: str, folder: Path
) -> tuple[list[str], list[str]]:
    """Check one benchmark's three files in `folder` before they are uploaded.

    Returns (errors, warnings). An error means the files break the schema and must
    not be uploaded: a missing file, bad metadata, wrong columns, unknown slugs,
    non-numeric values, duplicate rows. A warning is likely harmless but worth a
    look: metadata out of date with `config`, negative counts (e.g. answer tokens from
    inconsistent provider counts), values outside the metric's range, a CI that is
    missing or does not hold the value, item counts that do not add up to n_items,
    models or metrics missing from some rows.
    """
    folder = Path(folder)
    paths = [folder / f"{benchmark_slug}{suffix}" for suffix in FILE_SUFFIXES]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        return [f"{benchmark_slug}: missing {', '.join(missing)} in {folder}"], []
    metadata_path, metric_path, response_path = paths
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return [f"{metadata_path.name}: not valid JSON ({e})"], []
    required = ("schema_version", "benchmark_slug", "items_version", "n_items")
    absent = [
        key for key in (*required, "subsets", "metrics", "experiments") if key not in metadata
    ]
    if absent:
        return [f"{metadata_path.name}: missing keys {absent}"], []

    errors, warnings = [], []
    if metadata["schema_version"] != SCHEMA_VERSION:
        errors.append(
            f"{metadata_path.name}: schema_version {metadata['schema_version']}, "
            f"expected {SCHEMA_VERSION}"
        )
    if metadata["benchmark_slug"] != benchmark_slug:
        errors.append(f"{metadata_path.name}: benchmark_slug {metadata['benchmark_slug']}")
    experiments = [e["experiment_slug"] for e in metadata["experiments"]]
    if metadata != benchmark_metadata(config, benchmark_slug, experiments):
        warnings.append(
            f"{metadata_path.name}: differs from the results config; the files may "
            "be out of date (rewrite them?)"
        )

    tables = {}
    for path, columns in ((metric_path, METRIC_COLUMNS), (response_path, RESPONSE_COLUMNS)):
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        if list(table.columns) != columns:
            errors.append(f"{path.name}: columns {list(table.columns)}, expected {columns}")
        else:
            tables[path.name] = table
    if errors and len(tables) < 2:
        return errors, warnings

    subset_pairs = {("", "")} | {
        (subset["subset_key"], value["value"])
        for subset in metadata["subsets"]
        for value in subset["values"]
    }
    metrics = {m["metric_slug"]: m for m in metadata["metrics"]}
    for name, table in tables.items():
        is_metric_data = name == metric_path.name
        key = [*KEY_COLUMNS, "metric_slug"] if is_metric_data else KEY_COLUMNS
        first_value_column = len(key) + (1 if is_metric_data else 0)
        problems = {
            "benchmark_slug is not the file's": table["benchmark_slug"] != benchmark_slug,
            "experiment_slug not in the metadata": ~table["experiment_slug"].isin(experiments),
            "subset_key/subset_value not in the metadata": ~pd.Series(
                list(zip(table["subset_key"], table["subset_value"], strict=True)),
                index=table.index,
                dtype=object,
            ).isin(subset_pairs),
            "duplicate keys": table.duplicated(key, keep=False),
        }
        for column in table.columns[first_value_column:]:
            numbers = pd.to_numeric(table[column], errors="coerce")
            filled = table[column] != ""
            bad = filled & numbers.isna()
            if column in INTEGER_COLUMNS:
                bad |= filled & (numbers % 1 != 0)
                # a count can't be negative, but a token count derived from what the
                # provider reported can (answer = output - reasoning): a warning
                negative = numbers < 0
                if negative.any():
                    warnings.append(
                        f"{name}: {negative.sum()} rows with a negative {column} "
                        f"(e.g. row {negative.idxmax() + 2})"
                    )
            if column == "metric_value":
                bad |= ~filled
            problems[f"bad {column}"] = bad
        if is_metric_data:
            if table.empty:
                errors.append(f"{name}: no rows")
            problems["metric_slug not in the metadata"] = ~table["metric_slug"].isin(metrics)
            problems["benchmark_metric_slug is not <benchmark>-<metric>"] = (
                table["benchmark_metric_slug"] != benchmark_slug + "-" + table["metric_slug"]
            )
        errors.extend(
            f"{name}: {mask.sum()} rows with {problem} (e.g. row {mask.idxmax() + 2})"
            for problem, mask in problems.items()
            if mask.any()
        )
    if errors:
        return errors, warnings

    metric_data = tables[metric_path.name]
    response_data = tables[response_path.name]
    values = pd.to_numeric(metric_data["metric_value"])
    for metric_slug, metric in metrics.items():
        rows = metric_data["metric_slug"] == metric_slug
        low, high = metric.get("value_range") or (None, None)
        outside = rows & (
            (values < low if low is not None else False)
            | (values > high if high is not None else False)
        )
        if outside.any():
            warnings.append(
                f"{metric_path.name}: {outside.sum()} {metric_slug} values outside "
                f"{metric['value_range']}"
            )
        if metric.get("ci_method"):
            ci_low = pd.to_numeric(metric_data["metric_ci_low"])
            ci_high = pd.to_numeric(metric_data["metric_ci_high"])
            no_ci = rows & (ci_low.isna() | ci_high.isna())
            if no_ci.any():
                warnings.append(
                    f"{metric_path.name}: {no_ci.sum()} {metric_slug} rows without "
                    f"a CI (ci_method {metric['ci_method']})"
                )
            outside_ci = rows & ((values < ci_low) | (values > ci_high))
            if outside_ci.any():
                warnings.append(
                    f"{metric_path.name}: {outside_ci.sum()} {metric_slug} values outside their CI"
                )
    overall = metric_data["subset_key"] == ""
    n_items = pd.to_numeric(metric_data["n_items_counted"]) + pd.to_numeric(
        metric_data["n_items_null"]
    )
    # with nulls included, n_items_counted already holds them
    included = metric_data["metric_slug"].map(
        lambda s: bool(metrics.get(s, {}).get("null_values_included"))
    )
    n_items = n_items.where(~included, pd.to_numeric(metric_data["n_items_counted"]))
    wrong_count = overall & n_items.notna() & (n_items != metadata["n_items"])
    if wrong_count.any():
        warnings.append(
            f"{metric_path.name}: {wrong_count.sum()} overall rows that do not count "
            f"n_items ({metadata['n_items']}) items"
        )
    metric_models = set(metric_data["model_slug"])
    response_models = set(response_data["model_slug"])
    if metric_models != response_models:
        warnings.append(
            f"{benchmark_slug}: models only in metric_data "
            f"{sorted(metric_models - response_models)}, only in response_data "
            f"{sorted(response_models - metric_models)}"
        )
    metrics_per_block = metric_data.groupby(KEY_COLUMNS)["metric_slug"].nunique()
    short_blocks = metrics_per_block < metrics_per_block.max()
    if short_blocks.any():
        warnings.append(
            f"{metric_path.name}: {short_blocks.sum()} model blocks miss a metric "
            f"others have (e.g. {short_blocks.idxmax()})"
        )
    return errors, warnings
