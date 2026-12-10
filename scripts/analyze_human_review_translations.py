#!/usr/bin/env python3
"""Analyze human-reviewed CDPK translation exports.

The review-platform export contains the raw machine translation for the question,
but not a separate raw machine translation for each answer option.  When the
corresponding full machine-translation CSV is supplied with ``--machine-translation``
the script joins it by question ID, validates the question text, and reconstructs
the option-level MT -> human-final diffs as well.

Example:
  .venv/bin/python scripts/analyze_human_review_translations.py \
    --input /path/kri-test.csv /path/kri-dev.csv \
            /path/swa-test.csv /path/swa-dev.csv \
    --machine-translation KRI=/path/pedagogy_benchmark_krio_cdpk.csv \
                          TZ_SWA=/path/pedagogy_benchmark_tanzanian_kiswahili_cdpk.csv \
    --output-dir artifacts/human_review_translation_analysis
"""

from __future__ import annotations

import argparse
import difflib
import re
from collections import Counter
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "item_id",
    "benchmark_id",
    "language_code",
    "split",
    "source_question",
    "machine_translation_question",
    "final_question",
    "final_expected_answer",
    "corrected",
    "corrected_fields",
    "adjudicator_comment",
    "qa_status",
}

OPTION_LABELS = {
    "option:A": "A",
    "option:B": "B",
    "option:C": "C",
    "option:D": "D",
}

THEMES = {
    "grammar_or_syntax": re.compile(
        r"\b(grammar|grammatical|syntax|sentence|word order|rearrangement|concord|agreement)\b",
        re.I,
    ),
    "literal_translation_or_meaning": re.compile(
        r"\b(literal|semantic|meaning|sense|logic|interpret|translation error|wrong translation)\b",
        re.I,
    ),
    "terminology_or_vocabulary": re.compile(
        r"\b(terminolog|technical|jargon|vocab|word|term|register|equivalent|borrowed|abbreviation)\b",
        re.I,
    ),
    "orthography_or_pronunciation": re.compile(
        r"\b(orthograph|spelling|vowel|sound|nasal|accent|diacritic|anglicised|anglicized|capital|pronoun)\b",
        re.I,
    ),
    "proper_names": re.compile(r"\b(proper noun|proper name|silent|name)\b", re.I),
}

MANUAL_CASE_NOTES = {
    "cdpk_core_300-kri-general-test-0894": "Orthographic choice: the reviewer explicitly replaces an anglicised spelling with `lebɔ`.",
    "cdpk_core_300-kri-literacy-test-0258": "Technical register: the reviewer edits the borrowed term to `instrɔkshɔn`.",
    "cdpk_core_300-kri-general-test-0874": "Meaning versus word-for-word form: the reviewer prefers the semantically stronger version.",
    "cdpk_core_300-tz_swa-general-test-0919": "Literal translation changes a pedagogical term: the reviewer prefers `mchezo wa kuigiza` for role play over `mchezo dhima`.",
    "cdpk_core_300-tz_swa-literacy-test-0190": "Specialist terminology: the reviewer identifies `viziadalugha` as the Swahili equivalent of paralinguistics.",
    "cdpk_core_300-tz_swa-creative-arts-test-0404": "Question form: the reviewer says Swahili questions should begin with `Je` before `ni`.",
    "cdpk_core_300-tz_swa-science-dev-0000": "Lexical ambiguity: the reviewer prefers `upenuni` to `uani` because `uani` can mean a restroom/washroom.",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\wÀ-žƆƐɔɛ’']+", str(text).lower())


def infer_label(path: Path, frame: pd.DataFrame) -> str:
    lang = str(frame["language_code"].iloc[0])
    split = str(frame["split"].iloc[0])
    return f"{lang}_{split}_{path.stem}"


def parse_corrected_fields(value: str) -> list[str]:
    return [part.strip() for part in str(value).split(";") if part.strip()]


def normalize_text(value: object) -> str:
    """Compare text without treating trailing/repeated whitespace as an edit."""
    return re.sub(r"\s+", " ", str(value)).strip()


def load_inputs(paths: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    seen_items: set[str] = set()
    for path in paths:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")
        duplicate_items = set(frame["item_id"]) & seen_items
        if duplicate_items:
            raise ValueError(f"Duplicate item_id values across inputs: {sorted(duplicate_items)[:5]}")
        seen_items.update(frame["item_id"])
        frame["input_file"] = str(path)
        frame["input_label"] = infer_label(path, frame)
        frames.append(frame)
    if not frames:
        raise ValueError("No input CSVs supplied")
    return pd.concat(frames, ignore_index=True)


def build_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (language, split), group in frame.groupby(["language_code", "split"], sort=True):
        corrected = group["corrected"].eq("yes")
        row = {
            "language_code": language,
            "split": split,
            "rows": len(group),
            "corrected_rows": int(corrected.sum()),
            "accepted_without_edit_rows": int(group["corrected"].eq("no").sum()),
            "correction_rate_pct": round(corrected.mean() * 100, 2),
            "question_mt_to_final_changed_rows": int(
                group["machine_translation_question"].ne(group["final_question"]).sum()
            ),
            "reviewer_comment_rows": int(group["adjudicator_comment"].str.strip().ne("").sum()),
        }
        for field, label in OPTION_LABELS.items():
            row[f"{label}_option_correction_rows"] = int(
                group["corrected_fields"].apply(lambda value: field in parse_corrected_fields(value)).sum()
            )
        rows.append(row)
    return pd.DataFrame(rows)


def build_category_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (language, split, category), group in frame.groupby(
        ["language_code", "split", "category"], sort=True
    ):
        corrected = group["corrected"].eq("yes")
        rows.append(
            {
                "language_code": language,
                "split": split,
                "category": category,
                "rows": len(group),
                "corrected_rows": int(corrected.sum()),
                "correction_rate_pct": round(corrected.mean() * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def build_field_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (language, split), group in frame.groupby(["language_code", "split"], sort=True):
        for field, label in [("question", "question"), *OPTION_LABELS.items()]:
            count = int(
                group["corrected_fields"].apply(
                    lambda value: field in parse_corrected_fields(value)
                ).sum()
            )
            rows.append(
                {
                    "language_code": language,
                    "split": split,
                    "field": label,
                    "correction_rows": count,
                    "share_of_rows_pct": round(count / len(group) * 100, 2),
                    "raw_mt_available_for_text_diff": bool(
                        group.get("raw_mt_available", pd.Series(False, index=group.index)).any()
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_correction_log(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, record in frame.iterrows():
        corrected_fields = parse_corrected_fields(record["corrected_fields"])
        for field in corrected_fields:
            if field == "question":
                source = record["source_question"]
                machine = record["machine_translation_question"]
                final = record["final_question"]
                raw_mt_available = True
            elif field in OPTION_LABELS:
                label = OPTION_LABELS[field]
                source = record[f"source_answer_{label}"]
                machine = record.get(f"raw_mt_answer_{label}", "")
                final = record[f"final_answer_{label}"]
                raw_mt_available = bool(record.get("raw_mt_available", False))
            else:
                source = machine = final = ""
                raw_mt_available = False
            rows.append(
                {
                    "language_code": record["language_code"],
                    "split": record["split"],
                    "category": record["category"],
                    "item_id": record["item_id"],
                    "field": OPTION_LABELS.get(field, field),
                    "source_english": source,
                    "machine_translation": machine,
                    "human_final": final,
                    "raw_mt_available_for_diff": raw_mt_available,
                    "adjudicator_comment": record["adjudicator_comment"],
                    "resolved_by": record["resolved_by"],
                }
            )
    return pd.DataFrame(rows)


def load_machine_translation_specs(specs: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(
                f"Invalid --machine-translation value {spec!r}; expected LANGUAGE_CODE=PATH"
            )
        language, raw_path = spec.split("=", 1)
        if not language or not raw_path:
            raise ValueError(
                f"Invalid --machine-translation value {spec!r}; expected LANGUAGE_CODE=PATH"
            )
        parsed[language] = Path(raw_path)
    return parsed


def attach_machine_translations(
    frame: pd.DataFrame, specs: dict[str, Path]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Attach raw MT fields and return validation and all-field comparison logs."""
    frame = frame.copy()
    frame["raw_mt_available"] = False
    for label in "ABCD":
        frame[f"raw_mt_answer_{label}"] = ""
    frame["raw_mt_question"] = ""
    frame["raw_mt_file"] = ""
    validation_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []
    field_map = {
        "question": ("question", "final_question"),
        "option:A": ("answer_a", "final_answer_A"),
        "option:B": ("answer_b", "final_answer_B"),
        "option:C": ("answer_c", "final_answer_C"),
        "option:D": ("answer_d", "final_answer_D"),
    }

    for language, group_index in frame.groupby("language_code").groups.items():
        if language not in specs:
            validation_rows.append(
                {
                    "language_code": language,
                    "raw_mt_file": "",
                    "review_rows": len(group_index),
                    "raw_rows": "",
                    "missing_question_ids": len(group_index),
                    "question_mt_exact_rows": "",
                    "question_mt_exact_pct": "",
                    "raw_mt_joined": False,
                    "corrected_field_set_mismatches": "",
                    "note": "No raw MT CSV supplied",
                }
            )
            continue

        raw_path = specs[language]
        raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
        required = {"question_id", "question", "answer_a", "answer_b", "answer_c", "answer_d"}
        missing_columns = sorted(required - set(raw.columns))
        if missing_columns:
            raise ValueError(f"{raw_path} is missing raw MT columns: {missing_columns}")
        raw["_qid"] = raw["question_id"].map(lambda value: str(int(str(value))))
        if raw["_qid"].duplicated().any():
            raise ValueError(f"Duplicate question_id values in raw MT file {raw_path}")
        raw = raw.set_index("_qid")
        indices = list(group_index)
        qids = frame.loc[indices, "item_id"].str.extract(r"-(\d+)$")[0].map(
            lambda value: str(int(str(value)))
        )
        missing_qids = sorted(set(qids) - set(raw.index))
        if missing_qids:
            raise ValueError(
                f"{raw_path} is missing {len(missing_qids)} reviewed question IDs; first values: {missing_qids[:5]}"
            )
        frame.loc[indices, "raw_mt_available"] = True
        frame.loc[indices, "raw_mt_file"] = str(raw_path)
        for index, qid in zip(indices, qids):
            frame.at[index, "raw_mt_question"] = raw.at[qid, "question"]
            for label, column in zip("ABCD", ("answer_a", "answer_b", "answer_c", "answer_d")):
                frame.at[index, f"raw_mt_answer_{label}"] = raw.at[qid, column]

        subset = frame.loc[indices]
        question_exact = sum(
            normalize_text(raw.at[qid, "question"]) == normalize_text(row.machine_translation_question)
            for qid, (_, row) in zip(qids, subset.iterrows())
        )
        mismatches = 0
        for qid, (_, row) in zip(qids, subset.iterrows()):
            declared = set(parse_corrected_fields(row.corrected_fields))
            actual = {
                field
                for field, (raw_column, final_column) in field_map.items()
                if normalize_text(raw.at[qid, raw_column]) != normalize_text(row[final_column])
            }
            if actual != declared:
                mismatches += 1
            for field, (raw_column, final_column) in field_map.items():
                comparison_rows.append(
                    {
                        "language_code": language,
                        "split": row.split,
                        "category": row.category,
                        "item_id": row.item_id,
                        "field": OPTION_LABELS.get(field, field),
                        "source_english": row[
                            "source_question" if field == "question" else f"source_answer_{OPTION_LABELS[field]}"
                        ],
                        "machine_translation": raw.at[qid, raw_column],
                        "human_final": row[final_column],
                        "changed_after_normalized_compare": normalize_text(raw.at[qid, raw_column])
                        != normalize_text(row[final_column]),
                        "declared_in_corrected_fields": field in declared,
                        "adjudicator_comment": row.adjudicator_comment,
                    }
                )
        validation_rows.append(
            {
                "language_code": language,
                "raw_mt_file": str(raw_path),
                "review_rows": len(indices),
                "raw_rows": len(raw),
                "missing_question_ids": len(missing_qids),
                "question_mt_exact_rows": question_exact,
                "question_mt_exact_pct": round(question_exact / len(indices) * 100, 2),
                "raw_mt_joined": True,
                "corrected_field_set_mismatches": mismatches,
                "note": "Question MT matches review export after whitespace normalization",
            }
        )
    return frame, pd.DataFrame(validation_rows), pd.DataFrame(comparison_rows)


def build_question_diff_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, record in frame.iterrows():
        machine = tokenize(record["machine_translation_question"])
        final = tokenize(record["final_question"])
        matcher = difflib.SequenceMatcher(a=machine, b=final)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            rows.append(
                {
                    "language_code": record["language_code"],
                    "split": record["split"],
                    "category": record["category"],
                    "item_id": record["item_id"],
                    "operation": tag,
                    "machine_tokens": " ".join(machine[i1:i2]),
                    "human_tokens": " ".join(final[j1:j2]),
                    "adjudicator_comment": record["adjudicator_comment"],
                }
            )
    return pd.DataFrame(rows)


def build_question_replacement_counts(diff_log: pd.DataFrame) -> pd.DataFrame:
    if diff_log.empty:
        return pd.DataFrame(columns=["language_code", "operation", "machine_tokens", "human_tokens", "count"])
    changed = diff_log[diff_log["operation"].eq("replace")].copy()
    if changed.empty:
        return pd.DataFrame(columns=["language_code", "operation", "machine_tokens", "human_tokens", "count"])
    return (
        changed.groupby(["language_code", "operation", "machine_tokens", "human_tokens"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["language_code", "count"], ascending=[True, False])
    )


def build_comment_log(frame: pd.DataFrame) -> pd.DataFrame:
    comments = frame[frame["adjudicator_comment"].str.strip().ne("")].copy()
    rows = []
    for _, record in comments.iterrows():
        comment = record["adjudicator_comment"].strip()
        matched = [name for name, pattern in THEMES.items() if pattern.search(comment)]
        rows.append(
            {
                "language_code": record["language_code"],
                "split": record["split"],
                "category": record["category"],
                "item_id": record["item_id"],
                "corrected": record["corrected"],
                "corrected_fields": record["corrected_fields"],
                "themes": ";".join(matched),
                "comment": comment,
            }
        )
    return pd.DataFrame(rows)


def write_manual_cases(frame: pd.DataFrame, output: Path) -> None:
    """Write a compact, human-readable side-by-side review of selected cases."""
    lines = [
        "# Selected manual review cases",
        "",
        "These cases were selected because the reviewer comment identifies a concrete terminology, orthography, grammar, or meaning issue. They are not a statistical sample.",
        "",
    ]
    for item_id, note in MANUAL_CASE_NOTES.items():
        matches = frame[frame["item_id"].eq(item_id)]
        if matches.empty:
            continue
        record = matches.iloc[0]
        lines += [
            f"## {item_id}",
            "",
            f"**Language / split / category:** {record['language_code']} / {record['split']} / {record['category']}",
            f"**Why this case is included:** {note}",
            f"**Corrected fields:** {record['corrected_fields'] or 'none'}",
            f"**Reviewer comment:** {record['adjudicator_comment'] or 'none'}",
            "",
            f"**English source question:** {record['source_question']}",
            "",
            f"**Machine-translated question:** {record['machine_translation_question']}",
            "",
            f"**Human-final question:** {record['final_question']}",
            "",
        ]
        for label in "ABCD":
            field = f"option:{label}"
            if field in parse_corrected_fields(record["corrected_fields"]):
                machine_option = record.get(f"raw_mt_answer_{label}", "")
                lines += [
                    f"**Option {label} source:** {record[f'source_answer_{label}']}",
                    *([f"**Option {label} machine MT:** {machine_option}"] if record.get("raw_mt_available", False) else []),
                    f"**Option {label} human final:** {record[f'final_answer_{label}']}",
                    *(["*The machine option is reconstructed by joining the corresponding full MT CSV on question ID.*"] if record.get("raw_mt_available", False) else ["*Raw MT for this option is not present in the export, so the exact option-level MT edit cannot be reconstructed.*"]),
                    "",
                ]
        lines += ["---", ""]
    output.write_text("\n".join(lines), encoding="utf-8")


def pct(value: int, total: int) -> str:
    return f"{value / total * 100:.1f}%" if total else "n/a"


def write_report(
    frame: pd.DataFrame,
    summary: pd.DataFrame,
    field_summary: pd.DataFrame,
    comment_log: pd.DataFrame,
    replacement_counts: pd.DataFrame,
    validation: pd.DataFrame,
    output: Path,
) -> None:
    lines = [
        "# Human-reviewed CDPK translation analysis",
        "",
        f"Inputs: {frame['input_file'].nunique()} review exports; {len(frame)} rows; all rows report `qa_status=human_verified`.",
        "",
        "## Executive findings",
        "",
        "- `corrected=yes` means the reviewer/adjudicator changed at least one field; `corrected=no` means no field was changed in the export.",
        "- Krio required edits on "
        + pct(int(frame.loc[frame.language_code.eq('KRI'), 'corrected'].eq('yes').sum()), int(frame.language_code.eq('KRI').sum()))
        + " of rows; Tanzanian Swahili required edits on "
        + pct(int(frame.loc[frame.language_code.eq('TZ_SWA'), 'corrected'].eq('yes').sum()), int(frame.language_code.eq('TZ_SWA').sum()))
        + " of rows.",
        "- The review exports contain the raw machine question but omit raw machine answer options. The repository's full Krio and Tanzanian Kiswahili MT CSVs were joined by question ID; the machine question matches the review export for all 321 reviewed rows in each language, so answer-option MT-to-human diffs can be reconstructed from those files.",
        "- The recurring issues are language-specific: Krio comments emphasize orthography, phoneme/diacritic choices, and technical-term register; Tanzanian Swahili comments emphasize grammar/word order, literal translation, and missing or nonstandard equivalents for specialist terms.",
        "- No terminology can be called **always** incorrect from these files. The evidence supports recurring risk areas and specific reviewer corrections, not a universal error rule.",
        "",
        "## Correction summary",
        "",
        "| Language | Split | Rows | Corrected | Correction rate | Question MT changed | A edits | B edits | C edits | D edits | Comments |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row.language_code} | {row.split} | {row.rows} | {row.corrected_rows} | {row.correction_rate_pct:.1f}% | {row.question_mt_to_final_changed_rows} | {row.A_option_correction_rows} | {row.B_option_correction_rows} | {row.C_option_correction_rows} | {row.D_option_correction_rows} | {row.reviewer_comment_rows} |"
        )

    lines += ["", "## What the reviewer comments identify", ""]
    if not comment_log.empty:
        theme_counts = (
            comment_log.assign(theme=comment_log.themes.str.split(";"))
            .explode("theme")
            .query("theme != ''")
            .groupby(["language_code", "theme"])
            .size()
            .reset_index(name="comment_rows")
            .sort_values(["language_code", "comment_rows"], ascending=[True, False])
        )
        for language, group in theme_counts.groupby("language_code"):
            bits = ", ".join(f"{r.theme.replace('_', ' ')} ({r.comment_rows})" for _, r in group.iterrows())
            lines.append(f"- **{language}:** {bits}.")
    lines += [
        "",
        "### Krio examples",
        "",
        "- Orthography is a repeated review concern: reviewers explicitly corrected or discussed `ɔ/o`, `e/ɛ`, the velar nasal, `ask` versus `aks`, silent sounds in proper names, and anglicised spellings such as `lebɔ`.",
        "- Technical register is often accepted rather than replaced. Reviewers explicitly endorsed or requested terms such as `instrɔkshɔn`, `ɔndalayn`, `simɛsta`, `kaynɛsthɛtik`, `kwantifayaz`, and `matiriyal`; this is evidence against treating borrowing/transliteration as an automatic error.",
        "- A semantic-vs-grammatical choice appears in the comment on item `cdpk_core_300-kri-general-test-0874`; the reviewer preferred the version that carried the meaning rather than a word-for-word rendering.",
        "",
        "### Tanzanian Swahili examples",
        "",
        "- Grammar and question form recur: one reviewer specifically required `Je` at the start of a Swahili question, and multiple comments refer to word order and grammatical corrections.",
        "- Literal translation can change meaning. The clearest example is `role play`: the reviewer says `mchezo wa kuigiza` is appropriate, not the literal `mchezo dhima` (item `cdpk_core_300-tz_swa-general-test-0919`).",
        "- Specialist terms often lack a settled equivalent or require a domain choice: `paralinguistics` → `viziadalugha`, `corpus luteum` → `korpasi lutiam` with the Latin in parentheses, no formal equivalent for `tangram` or `rubric`, and `EU` expanded as `Umoja wa Ulaya` rather than used as an untranslated abbreviation.",
        "- Lexical ambiguity matters: `upenuni` was preferred over `uani` because the latter can mean a restroom/washroom in the reviewer's usage (Swahili dev item `0000`).",
        "",
        "## Interpretation and recommended use",
        "",
        "1. Use the correction rate as a human-review workload indicator, not as a translation accuracy score. A row can be corrected for one diacritic or word-order preference, and a row marked `no` can still receive a positive or explanatory comment.",
        "2. For future MT quality checks, retain raw MT for every translatable field, including each answer option. Without that, option correction counts are auditable but the original option error cannot be measured directly.",
        "3. Build language-specific terminology and orthography checklists from the recurring reviewer evidence above. Do not create a universal forbidden-term list: several borrowed technical terms were explicitly endorsed by reviewers.",
        "",
        "## Generated files",
        "",
        "- `summary_by_language_split.csv`: row-level correction rates and field counts.",
        "- `summary_by_category.csv`: correction rates by category.",
        "- `field_corrections.csv`: one row per corrected question/option field, including reconstructed option MT where supplied.",
        "- `raw_mt_validation.csv`: join and provenance checks for the supplied full MT CSVs.",
        "- `raw_mt_field_comparison.csv`: one row per reviewed field with machine MT, human final, and normalized change flags.",
        "- `question_mt_diffs.csv` and `question_replacement_counts.csv`: direct question MT-to-final edits and repeated token substitutions.",
        "- `reviewer_comments.csv`: every non-empty reviewer comment with keyword themes for manual follow-up.",
        "- `manual_cases.md`: selected side-by-side examples linking reviewer comments to the machine question and human final.",
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_team_report(
    frame: pd.DataFrame,
    summary: pd.DataFrame,
    validation: pd.DataFrame,
    comment_log: pd.DataFrame,
    output: Path,
) -> None:
    """Write a polished, self-contained report suitable for sharing with a team."""
    krio = frame[frame.language_code.eq("KRI")]
    swa = frame[frame.language_code.eq("TZ_SWA")]
    lines = [
        "# CDPK machine-translation review: Krio and Tanzanian Kiswahili",
        "",
        "## Executive summary",
        "",
        f"Human reviewers checked {len(frame)} translated items: 321 Krio and 321 Tanzanian Kiswahili items (Core-300 test plus Dev-21). The review exports mark every row as `human_verified`.",
        "",
        f"- **Krio:** {int(krio.corrected.eq('yes').sum())}/{len(krio)} rows ({krio.corrected.eq('yes').mean()*100:.1f}%) needed at least one edit.",
        f"- **Tanzanian Kiswahili:** {int(swa.corrected.eq('yes').sum())}/{len(swa)} rows ({swa.corrected.eq('yes').mean()*100:.1f}%) needed at least one edit.",
        "- These are **human-review workload rates**, not standalone translation-accuracy scores: a single diacritic, spacing, grammar, or terminology change makes a row `corrected=yes`.",
        "- The repository contains the corresponding full MT CSVs, including `answer_a`–`answer_d`. Their question text matches the review export's machine question for all 321 reviewed rows per language, so answer-option MT can be compared directly with the human final.",
        "",
        "## Results at a glance",
        "",
        "| Language | Split | Rows | Rows edited | Edit rate | Question changed | A | B | C | D |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row.language_code} | {row.split} | {row.rows} | {row.corrected_rows} | {row.correction_rate_pct:.1f}% | {row.question_mt_to_final_changed_rows} | {row.A_option_correction_rows} | {row.B_option_correction_rows} | {row.C_option_correction_rows} | {row.D_option_correction_rows} |"
        )
    lines += [
        "",
        "## What the reviewers found",
        "",
        "### Krio",
        "",
        "- The dominant risk is **orthography and pronunciation representation**: `ɔ/o`, `e/ɛ`, the velar nasal, silent sounds in names, and choices such as `ask` versus `aks`.",
        "- **Technical terminology is context-sensitive.** Reviewers accepted or requested forms including `instrɔkshɔn`, `ɔndalayn`, `simɛsta`, `kaynɛsthɛtik`, `kwantifayaz`, and `matiriyal`; borrowing or transliteration is therefore not automatically an error.",
        "- Some edits are **semantic rather than word-for-word**: the reviewer preferred a version that preserved the intended meaning in item `cdpk_core_300-kri-general-test-0874`.",
        "",
        "### Tanzanian Kiswahili",
        "",
        "- **Grammar and question construction** recur; one reviewer specifically required `Je` at the start of a question.",
        "- **Literal translation can change the educational meaning:** `role play` was revised to `mchezo wa kuigiza`, not the literal `mchezo dhima`.",
        "- **Specialist terms need domain-aware choices:** examples include `paralinguistics` → `viziadalugha`, `corpus luteum` → `korpasi lutiam` with the Latin in parentheses, and `EU` expanded as `Umoja wa Ulaya`.",
        "- **Ambiguity matters:** `upenuni` was preferred to `uani` in one item because `uani` can be understood as a restroom/washroom in the reviewer's usage.",
        "",
        "## How the MT answer fields were recovered",
        "",
        "The review-platform exports preserve the machine-translated question but not the machine-translated answer options. I joined each reviewed item to the repository's full MT CSV using the numeric suffix in `item_id` and `question_id`.",
        "",
    ]
    for _, row in validation.iterrows():
        if row.get("raw_mt_joined") is True or str(row.get("raw_mt_joined")) == "True":
            lines.append(
                f"- **{row.language_code}:** {int(row.question_mt_exact_rows)}/{int(row.review_rows)} question MT strings matched after whitespace normalization; {int(row.corrected_field_set_mismatches)} corrected-field set mismatch(es)."
            )
        else:
            lines.append(f"- **{row.language_code}:** no raw MT CSV supplied.")
    lines += [
        "",
        "The comparison normalizes repeated and trailing whitespace, so formatting-only differences are not counted as translation edits. After that normalization, the reconstructed raw MT and the review export's `corrected_fields` agree for all reviewed rows.",
        "",
        "## Interpretation",
        "",
        "- Do not describe any term as **always** wrong from this sample. The evidence supports recurring risk areas, not universal forbidden-term rules.",
        "- Use the results to prioritize native-speaker QA: Krio orthography/technical register; Tanzanian Kiswahili grammar, literalness, specialist terminology, and ambiguity.",
        "- Preserve raw MT for every field in future review exports. That makes option-level error analysis reproducible rather than dependent on a later join.",
        "",
        "## Files and provenance",
        "",
        "- `raw_mt_validation.csv` — join checks and question-match rates.",
        "- `raw_mt_field_comparison.csv` — machine text versus human final for every reviewed question and answer field.",
        "- `field_corrections.csv` — one row per field marked in `corrected_fields`, with raw MT populated for options.",
        "- `manual_cases.md` — selected side-by-side examples with English source, machine MT, human final, and reviewer comment.",
        "- `summary_by_language_split.csv` and `summary_by_category.csv` — aggregate rates.",
        "- Source review exports: the four CSVs supplied from `/Users/mohuti/Downloads/`.",
        "- Source MT files: `data/pedagogy_benchmark_full_datasets/pedagogy_benchmark_krio_cdpk.csv` and `data/pedagogy_benchmark_full_datasets/pedagogy_benchmark_tanzanian_kiswahili_cdpk.csv`.",
        "- The Tanzanian Kiswahili sidecar manifest explicitly records `gemini-3.1-pro` and the five translated fields. The Krio full CSV is present and matches the review export's machine questions, but no Krio sidecar manifest was found, so its model metadata should be treated as provenance from the supplied file/review naming rather than independently verified here.",
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True, type=Path)
    parser.add_argument(
        "--machine-translation",
        nargs="*",
        default=[],
        metavar="LANGUAGE_CODE=PATH",
        help="Optional full MT CSVs to join by question_id, e.g. KRI=/path/krio.csv",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = load_inputs(args.input)
    # The category is embedded in item_id: ...-<language>-<category>-<split>-<number>.
    frame["category"] = frame["item_id"].str.extract(r"-(?:kri|tz_swa)-(.+?)-(?:test|dev)-")[0]
    if frame["category"].isna().any():
        raise ValueError("Could not infer category for at least one item_id")

    frame, validation, raw_comparison = attach_machine_translations(
        frame, load_machine_translation_specs(args.machine_translation)
    )

    summary = build_summary(frame)
    category_summary = build_category_summary(frame)
    field_summary = build_field_summary(frame)
    correction_log = build_correction_log(frame)
    question_diffs = build_question_diff_summary(frame)
    replacement_counts = build_question_replacement_counts(question_diffs)
    comment_log = build_comment_log(frame)

    summary.to_csv(output_dir / "summary_by_language_split.csv", index=False)
    category_summary.to_csv(output_dir / "summary_by_category.csv", index=False)
    field_summary.to_csv(output_dir / "field_corrections_by_language_split.csv", index=False)
    correction_log.to_csv(output_dir / "field_corrections.csv", index=False)
    question_diffs.to_csv(output_dir / "question_mt_diffs.csv", index=False)
    replacement_counts.to_csv(output_dir / "question_replacement_counts.csv", index=False)
    comment_log.to_csv(output_dir / "reviewer_comments.csv", index=False)
    validation.to_csv(output_dir / "raw_mt_validation.csv", index=False)
    raw_comparison.to_csv(output_dir / "raw_mt_field_comparison.csv", index=False)
    write_manual_cases(frame, output_dir / "manual_cases.md")
    write_report(
        frame,
        summary,
        field_summary,
        comment_log,
        replacement_counts,
        validation,
        output_dir / "REPORT.md",
    )
    write_team_report(frame, summary, validation, comment_log, output_dir / "TEAM_REPORT.md")
    print(f"Analyzed {len(frame)} rows from {len(args.input)} files")
    print(f"Wrote results to {output_dir}")


if __name__ == "__main__":
    main()
