"""Finalize human-reviewed CDPK Core300 exports for evaluation and publication.

The translation review platform exports the 21 few-shot (``dev``) items and
the 300 scored (``test``) items separately.  This script validates both files
against the frozen English Core300 package and the exact machine-translation
package, then creates three synchronized outputs:

* a canonical reviewed dataset under ``data/final/``;
* the category CSVs and YAML files used by the multilingual benchmark runner;
* a public, reviewer-anonymized Hugging Face package under ``build/huggingface/``.

It never publishes to Hugging Face and never calls a model API.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VERSION = "core300-human-reviewed-v1"
BENCHMARK_ID = "CDPK_CORE_300"
SPLIT_SIZES = {"dev": 21, "test": 300}
CATEGORIES = [
    "Science",
    "Literacy",
    "Creative arts",
    "Maths",
    "Social studies",
    "Technology",
    "General",
]

EXPORT_REQUIRED = [
    "item_id",
    "benchmark_id",
    "language_code",
    "split",
    "source_question",
    "source_answer_A",
    "source_answer_B",
    "source_answer_C",
    "source_answer_D",
    "machine_translation_question",
    "final_question",
    "final_answer_A",
    "final_answer_B",
    "final_answer_C",
    "final_answer_D",
    "final_expected_answer",
    "qa_status",
    "review_count",
]
CANONICAL_COLUMNS = [
    "question_id",
    "split",
    "question",
    "answer_a",
    "answer_b",
    "answer_c",
    "answer_d",
    "answer_e",
    "answer_f",
    "answer_g",
    "correct_answer",
    "category",
    "pedagogical_subdomain",
    "age_group",
    "year",
    "secondary_category",
]
PUBLIC_COLUMNS = [
    *CANONICAL_COLUMNS,
    "language_code",
    "language",
    "benchmark_id",
    "benchmark_version",
]


class PreparationError(ValueError):
    """Raised when an input fails a reproducibility or integrity gate."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def category_slug(value: str) -> str:
    return value.lower().replace(" ", "_")


def normalized(value: str) -> str:
    # CSV readers preserve embedded CRLF line endings while browser exports
    # normalize them to LF.  They are textually equivalent for this benchmark.
    return unicodedata.normalize("NFC", str(value)).replace("\r\n", "\n").replace("\r", "\n").strip()


def require_columns(df: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise PreparationError(f"{label}: missing columns {missing}")


def require_single_value(df: pd.DataFrame, column: str, expected: str, label: str) -> None:
    values = sorted(set(df[column]))
    if values != [expected]:
        raise PreparationError(f"{label}: {column} must be {expected!r}, found {values}")


def parse_question_ids(series: pd.Series, label: str) -> pd.Series:
    parsed = series.str.extract(r"-(\d+)$", expand=False)
    if parsed.isna().any():
        bad = series[parsed.isna()].head(5).tolist()
        raise PreparationError(f"{label}: item_id does not end in a numeric question ID: {bad}")
    return parsed.astype(int).astype(str)


def validate_export(
    path: Path,
    split: str,
    platform_language_code: str,
) -> pd.DataFrame:
    label = f"{path.name} ({split})"
    df = read_csv(path)
    require_columns(df, EXPORT_REQUIRED, label)
    if len(df) != SPLIT_SIZES[split]:
        raise PreparationError(
            f"{label}: expected {SPLIT_SIZES[split]} rows, found {len(df)}"
        )
    require_single_value(df, "benchmark_id", BENCHMARK_ID, label)
    require_single_value(df, "language_code", platform_language_code, label)
    require_single_value(df, "split", split, label)
    require_single_value(df, "qa_status", "human_verified", label)
    require_single_value(df, "review_count", "2/2", label)

    df = df.copy()
    df["question_id"] = parse_question_ids(df["item_id"], label)
    if df["question_id"].duplicated().any():
        duplicates = df.loc[df["question_id"].duplicated(), "question_id"].tolist()
        raise PreparationError(f"{label}: duplicate question IDs {duplicates[:10]}")

    required_text = [
        "source_question",
        "source_answer_A",
        "source_answer_B",
        "source_answer_C",
        "source_answer_D",
        "machine_translation_question",
        "final_question",
        "final_answer_A",
        "final_answer_B",
        "final_answer_C",
        "final_answer_D",
        "final_expected_answer",
    ]
    blank_counts = {column: int(df[column].map(normalized).eq("").sum()) for column in required_text}
    blank_counts = {column: count for column, count in blank_counts.items() if count}
    if blank_counts:
        raise PreparationError(f"{label}: blank required fields {blank_counts}")
    invalid_answers = sorted(set(df["final_expected_answer"]) - set("ABCD"))
    if invalid_answers:
        raise PreparationError(f"{label}: invalid expected answers {invalid_answers}")
    return df


def validate_reference(df: pd.DataFrame, label: str) -> pd.DataFrame:
    require_columns(df, CANONICAL_COLUMNS, label)
    if len(df) != sum(SPLIT_SIZES.values()):
        raise PreparationError(f"{label}: expected 321 rows, found {len(df)}")
    if df["question_id"].duplicated().any():
        raise PreparationError(f"{label}: duplicate question_id values")
    counts = df["split"].value_counts().to_dict()
    if counts != SPLIT_SIZES:
        raise PreparationError(f"{label}: expected split counts {SPLIT_SIZES}, found {counts}")
    if set(df["category"]) != set(CATEGORIES):
        raise PreparationError(f"{label}: unexpected categories {sorted(set(df['category']))}")
    return df.copy()


def compare_series(left: pd.Series, right: pd.Series) -> pd.Series:
    return left.map(normalized).eq(right.map(normalized))


def finalize_split(
    export: pd.DataFrame,
    canonical: pd.DataFrame,
    machine: pd.DataFrame,
    split: str,
) -> pd.DataFrame:
    label = f"reviewed {split} export"
    expected = canonical.loc[canonical["split"].eq(split)].copy()
    expected_ids = set(expected["question_id"])
    export_ids = set(export["question_id"])
    if export_ids != expected_ids:
        raise PreparationError(
            f"{label}: IDs differ from frozen Core300; missing={sorted(expected_ids-export_ids)[:10]}, "
            f"extra={sorted(export_ids-expected_ids)[:10]}"
        )

    export = export.set_index("question_id").loc[expected["question_id"]]
    canonical_indexed = canonical.set_index("question_id").loc[expected["question_id"]]
    machine_indexed = machine.set_index("question_id").loc[expected["question_id"]]

    source_map = {
        "source_question": "question",
        "source_answer_A": "answer_a",
        "source_answer_B": "answer_b",
        "source_answer_C": "answer_c",
        "source_answer_D": "answer_d",
        "final_expected_answer": "correct_answer",
    }
    for export_column, canonical_column in source_map.items():
        matches = compare_series(export[export_column], canonical_indexed[canonical_column])
        if not matches.all():
            bad = expected.loc[~matches.to_numpy(), "question_id"].head(10).tolist()
            raise PreparationError(
                f"{label}: {export_column} differs from canonical {canonical_column} for IDs {bad}"
            )

    machine_matches = compare_series(
        export["machine_translation_question"], machine_indexed["question"]
    )
    if not machine_matches.all():
        bad = expected.loc[~machine_matches.to_numpy(), "question_id"].head(10).tolist()
        raise PreparationError(
            f"{label}: machine question differs from the supplied translation package for IDs {bad}"
        )

    final = canonical_indexed.reset_index()[CANONICAL_COLUMNS].copy()
    final["question"] = export["final_question"].map(normalized).to_numpy()
    for letter in "abcd":
        final[f"answer_{letter}"] = export[f"final_answer_{letter.upper()}"] .map(normalized).to_numpy()
    final["correct_answer"] = export["final_expected_answer"].to_numpy()
    return final


def public_frame(
    final: pd.DataFrame,
    language_code: str,
    language_name: str,
    version: str,
    translation_model: str,
) -> pd.DataFrame:
    public = final.copy()
    public["language_code"] = language_code
    public["language"] = language_name
    public["benchmark_id"] = BENCHMARK_ID
    public["benchmark_version"] = version
    return public[PUBLIC_COLUMNS]


def evaluation_frame(final: pd.DataFrame, language_name: str) -> pd.DataFrame:
    result = final.copy()
    result.insert(0, "Source", f"Pedagogy Benchmark {language_name} human-reviewed Core300")
    return result


def yaml_config(slug: str, category: str) -> dict:
    cat = category_slug(category)
    base = f"{slug}/CDPK_per_category/{cat}/CDPK_{slug}_{cat}"
    return {
        "test_file": f"{base}_test.csv",
        "test_header": 0,
        "example_file": f"{base}_dev.csv",
        "example_header": 0,
        "choices": list("ABCDEFG"),
        "choice_cols": [3, 4, 5, 6, 7, 8, 9],
        "answer_col": 10,
        "question_col": 2,
        "example_rows": [0, 1, 2],
    }


def ensure_targets_absent(paths: list[Path], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        shown = "\n  ".join(str(path) for path in existing[:20])
        raise FileExistsError(f"Refusing to overwrite {len(existing)} files:\n  {shown}")


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def write_hf_readme(hf_root: Path, version: str, final_root: Path) -> None:
    configs = []
    languages = []
    translation_models = set()
    for test_path in sorted(hf_root.glob("*/test.csv")):
        details = read_csv(test_path).iloc[0]
        code = details["language_code"]
        languages.append(details["language"])
        provenance_path = final_root / code / "provenance.json"
        if provenance_path.exists():
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            translation_models.add(provenance["translation_model"])
        configs.append(
            {
                "config_name": code,
                "data_files": [
                    {"split": "dev", "path": f"{code}/dev.csv"},
                    {"split": "test", "path": f"{code}/test.csv"},
                ],
            }
        )
    frontmatter = yaml.safe_dump(
        {
            "configs": configs,
            "license": "mit",
            "task_categories": ["question-answering"],
            "language": sorted({c["config_name"].split("-")[0] for c in configs}),
            "pretty_name": "CDPK Core300 Human-Reviewed Multilingual Benchmark",
        },
        sort_keys=False,
        allow_unicode=True,
    ).strip()
    body = f"""---
{frontmatter}
---

# CDPK Core300 human-reviewed multilingual benchmark

This dataset contains the `{version}` release of the multilingual CDPK Pedagogy Benchmark.
It is intended for evaluating multiple-choice pedagogical knowledge in languages other than
English.

## Languages and splits

Available languages: {", ".join(languages)}.

Additional human-reviewed language configurations will be added as they become available.

Each language configuration contains:

- `dev`: 21 few-shot examples (three per benchmark category);
- `test`: 300 scored Core300 items.

Load a language with:

```python
from datasets import load_dataset

dataset = load_dataset("AI-for-Education/pedagogy-benchmark-core300-human-reviewed", "kri")
```

Replace `kri` with `swa-tz` for Tanzanian Kiswahili. The `dev` split is intended as
few-shot context and must not be included in the reported test score.

## Translation and human review

The initial translations were generated with {", ".join(sorted(translation_models))}. Every
released item was subsequently reviewed by two human reviewers, and the text in this dataset is
the resolved final version. Reviewer identities, comments, and internal adjudication fields are
not included.

The initial translation model is documented here as release-level provenance; it is not repeated
in every dataset row. The released text is the resolved human-reviewed version rather than the raw
machine output.

## Dataset fields

- `question_id`: stable ID inherited from the frozen English Core300 selection
- `question`: human-reviewed question text
- `answer_a`–`answer_g`: answer choices (unused optional choices are empty)
- `correct_answer`: correct choice letter
- `category`, `pedagogical_subdomain`, `age_group`, `year`, `secondary_category`: benchmark metadata
- `language_code`, `language`: language metadata
- `benchmark_id`, `benchmark_version`: release identifiers

## Source

This is a 300-item subset of the CDPK benchmark introduced in *Benchmarking the Pedagogical
Knowledge of Large Language Models*: https://arxiv.org/abs/2506.18710

## License

MIT.
"""
    (hf_root / "README.md").write_text(body, encoding="utf-8")


def prepare_language(
    *,
    test_export_path: Path,
    dev_export_path: Path,
    canonical_english_path: Path,
    machine_translation_path: Path,
    language_code: str,
    platform_language_code: str,
    language_name: str,
    language_key: str,
    slug: str,
    translation_model: str,
    version: str = DEFAULT_VERSION,
    final_root: Path | None = None,
    hf_root: Path | None = None,
    data_root: Path | None = None,
    configs_root: Path | None = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict:
    final_root = final_root or ROOT / "data" / "final" / version
    hf_root = hf_root or ROOT / "build" / "huggingface" / version
    data_root = data_root or ROOT / "data"
    configs_root = configs_root or ROOT / "configs" / "questions"

    dev_export = validate_export(dev_export_path, "dev", platform_language_code)
    test_export = validate_export(test_export_path, "test", platform_language_code)
    if set(dev_export["question_id"]) & set(test_export["question_id"]):
        raise PreparationError("dev and test exports contain overlapping question IDs")

    canonical = validate_reference(read_csv(canonical_english_path), "canonical English")
    machine = validate_reference(read_csv(machine_translation_path), "machine translation")
    if not canonical["question_id"].equals(machine["question_id"]):
        raise PreparationError("machine translation question IDs/order differ from canonical English")
    for column in ["split", "correct_answer", "category", "pedagogical_subdomain", "age_group", "year", "secondary_category"]:
        if not compare_series(canonical[column], machine[column]).all():
            raise PreparationError(f"machine translation metadata differs from English in {column}")

    final_dev = finalize_split(dev_export, canonical, machine, "dev")
    final_test = finalize_split(test_export, canonical, machine, "test")
    final_combined = pd.concat([final_dev, final_test], ignore_index=True)

    language_final = final_root / language_code
    language_hf = hf_root / language_code
    eval_paths = []
    yaml_paths = []
    for category in CATEGORIES:
        cat = category_slug(category)
        folder = data_root / slug / "CDPK_per_category" / cat
        eval_paths.extend(
            [
                folder / f"CDPK_{slug}_{cat}_dev.csv",
                folder / f"CDPK_{slug}_{cat}_test.csv",
            ]
        )
        yaml_paths.append(configs_root / f"CDPK_{slug}_{cat}.yaml")
    targets = [
        language_final / "dev.csv",
        language_final / "test.csv",
        language_final / "provenance.json",
        language_hf / "dev.csv",
        language_hf / "test.csv",
        *eval_paths,
        *yaml_paths,
    ]
    if not dry_run:
        ensure_targets_absent(targets, overwrite)

    provenance = {
        "benchmark_id": BENCHMARK_ID,
        "benchmark_version": version,
        "language_code": language_code,
        "platform_language_code": platform_language_code,
        "language_name": language_name,
        "language_key": language_key,
        "evaluation_slug": slug,
        "translation_model": translation_model,
        "splits": SPLIT_SIZES,
        "inputs": {
            "dev_export": {"filename": dev_export_path.name, "sha256": sha256(dev_export_path)},
            "test_export": {"filename": test_export_path.name, "sha256": sha256(test_export_path)},
            "canonical_english": {"filename": canonical_english_path.name, "sha256": sha256(canonical_english_path)},
            "machine_translation": {"filename": machine_translation_path.name, "sha256": sha256(machine_translation_path)},
        },
        "review_status": "human_verified_2_of_2",
    }

    if dry_run:
        return provenance

    write_csv(final_dev, language_final / "dev.csv")
    write_csv(final_test, language_final / "test.csv")
    (language_final / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    write_csv(public_frame(final_dev, language_code, language_name, version, translation_model), language_hf / "dev.csv")
    write_csv(public_frame(final_test, language_code, language_name, version, translation_model), language_hf / "test.csv")
    evaluation = evaluation_frame(final_combined, language_name)
    for category in CATEGORIES:
        cat = category_slug(category)
        folder = data_root / slug / "CDPK_per_category" / cat
        for split in ("dev", "test"):
            subset = evaluation.loc[
                evaluation["category"].eq(category) & evaluation["split"].eq(split)
            ].drop(columns="split")
            expected = 3 if split == "dev" else int(final_test["category"].eq(category).sum())
            if len(subset) != expected:
                raise PreparationError(
                    f"{language_code}/{category}/{split}: expected {expected} rows, found {len(subset)}"
                )
            write_csv(subset, folder / f"CDPK_{slug}_{cat}_{split}.csv")
        config_path = configs_root / f"CDPK_{slug}_{cat}.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            yaml.safe_dump(yaml_config(slug, category), sort_keys=False), encoding="utf-8"
        )

    hf_root.mkdir(parents=True, exist_ok=True)
    write_hf_readme(hf_root, version, final_root)
    return provenance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--test-export", required=True, type=Path)
    parser.add_argument("--dev-export", required=True, type=Path)
    parser.add_argument("--canonical-english", required=True, type=Path)
    parser.add_argument("--machine-translation", required=True, type=Path)
    parser.add_argument("--language-code", required=True, help="Public code, e.g. kri or swa-tz")
    parser.add_argument("--platform-language-code", required=True, help="Export code, e.g. KRI or TZ_SWA")
    parser.add_argument("--language-name", required=True)
    parser.add_argument("--language-key", required=True, help="Key added to language_prompts.py")
    parser.add_argument("--slug", required=True, help="Evaluation data/config slug")
    parser.add_argument("--translation-model", default="gemini-3.1-pro")
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--final-root", type=Path)
    parser.add_argument("--hf-root", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--configs-root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    provenance = prepare_language(
        test_export_path=args.test_export,
        dev_export_path=args.dev_export,
        canonical_english_path=args.canonical_english,
        machine_translation_path=args.machine_translation,
        language_code=args.language_code,
        platform_language_code=args.platform_language_code,
        language_name=args.language_name,
        language_key=args.language_key,
        slug=args.slug,
        translation_model=args.translation_model,
        version=args.version,
        final_root=args.final_root,
        hf_root=args.hf_root,
        data_root=args.data_root,
        configs_root=args.configs_root,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )
    action = "validated" if args.dry_run else "prepared"
    print(
        f"PASS: {action} {provenance['language_name']} with "
        f"{SPLIT_SIZES['dev']} dev + {SPLIT_SIZES['test']} test items"
    )
    if args.dry_run:
        print("Dry run: no files were written.")
    else:
        print(f"Evaluation language key: {provenance['language_key']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
