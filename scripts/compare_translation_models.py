"""Compare Gemini translation aliases on identical Core300 items.

Records translations, latency, API token usage and registry-price cost estimates so
the production translation model can be selected before a full language run.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

from cdpk.core300_source import TRANSLATION_SOURCE
from cdpk.translation_models import resolve_gemini_model
from translate_cdpk_gemini import (
    TRANSLATED_COLUMNS,
    TranslatedItem,
    generation_config,
    prompt_for,
    validate_candidate,
)


DEFAULT_MODELS = ("gemini-4-carbon-low", "gemini-4-carbon-medium")


def comparison_items(source: pd.DataFrame, per_category: int) -> pd.DataFrame:
    """Select the same deterministic scored items across every CDPK category."""

    test = source.loc[source["split"] == "test"]
    selected = test.groupby("category", sort=True, group_keys=False).head(per_category)
    return selected.sort_values(["category", "question_id"]).reset_index(drop=True)


def parsed_translation(response: types.GenerateContentResponse, row: pd.Series) -> dict[str, str]:
    parsed = response.parsed
    if parsed is None:
        parsed = TranslatedItem.model_validate_json(response.text)
    result = parsed.model_dump() if isinstance(parsed, BaseModel) else TranslatedItem.model_validate(parsed).model_dump()
    for column, value in result.items():
        validate_candidate(str(row[column]), value)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", required=True)
    parser.add_argument("--language-code", required=True)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--input", type=Path, default=TRANSLATION_SOURCE)
    parser.add_argument("--per-category", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("build/translations/core300-v2/model-comparison"))
    args = parser.parse_args()

    if args.env_file:
        load_dotenv(args.env_file, override=True)
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY was not found in the environment")
    if args.per_category < 1:
        raise ValueError("--per-category must be at least 1")

    source = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    selected = comparison_items(source, args.per_category)
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=args.timeout_seconds * 1000),
    )
    records: list[dict] = []
    for alias in args.models:
        model = resolve_gemini_model(alias)
        print(
            f"{alias}: api={model.api_model}, thinking={model.thinking_level}, "
            f"prices=${model.input_price_usd_per_mtok:g}/${model.output_price_usd_per_mtok:g} per Mtok",
            flush=True,
        )
        for _, row in selected.iterrows():
            started = time.perf_counter()
            response = client.models.generate_content(
                model=model.api_model,
                contents=prompt_for(row, args.language),
                config=generation_config(
                    TranslatedItem,
                    thinking_budget=0,
                    max_output_tokens=8192,
                    thinking_level=model.thinking_level,
                ),
            )
            latency = time.perf_counter() - started
            translated = parsed_translation(response, row)
            usage = response.usage_metadata
            prompt_tokens = int(usage.prompt_token_count or 0) if usage else 0
            candidate_tokens = int(usage.candidates_token_count or 0) if usage else 0
            thinking_tokens = int(usage.thoughts_token_count or 0) if usage else 0
            estimated_cost = (
                prompt_tokens * model.input_price_usd_per_mtok
                + (candidate_tokens + thinking_tokens) * model.output_price_usd_per_mtok
            ) / 1_000_000
            record = {
                "model": alias,
                "api_model": model.api_model,
                "thinking_level": model.thinking_level,
                "language": args.language,
                "language_code": args.language_code,
                "question_id": row["question_id"],
                "category": row["category"],
                "latency_seconds": latency,
                "prompt_tokens": prompt_tokens,
                "candidate_tokens": candidate_tokens,
                "thinking_tokens": thinking_tokens,
                "total_tokens": int(usage.total_token_count or 0) if usage else 0,
                "estimated_cost_usd": estimated_cost,
                **translated,
            }
            records.append(record)
            print(
                f"{alias} {row['question_id']}: {latency:.1f}s, "
                f"{prompt_tokens}/{candidate_tokens}/{thinking_tokens} tokens, "
                f"${estimated_cost:.5f}",
                flush=True,
            )

    results = pd.DataFrame(records)
    summary = (
        results.groupby(["model", "api_model", "thinking_level"], as_index=False)
        .agg(
            items=("question_id", "size"),
            mean_latency_seconds=("latency_seconds", "mean"),
            median_latency_seconds=("latency_seconds", "median"),
            total_prompt_tokens=("prompt_tokens", "sum"),
            total_candidate_tokens=("candidate_tokens", "sum"),
            total_thinking_tokens=("thinking_tokens", "sum"),
            estimated_cost_usd=("estimated_cost_usd", "sum"),
        )
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = f"{args.language_code}-carbon-low-vs-medium-{stamp}"
    results_path = args.output_dir / f"{stem}-items.csv"
    summary_path = args.output_dir / f"{stem}-summary.csv"
    metadata_path = args.output_dir / f"{stem}.json"
    results.to_csv(results_path, index=False)
    summary.to_csv(summary_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "language": args.language,
                "language_code": args.language_code,
                "models": args.models,
                "registry_sha256": {
                    alias: resolve_gemini_model(alias).registry_sha256
                    for alias in args.models
                },
                "items_per_category": args.per_category,
                "item_count_per_model": len(selected),
                "results": str(results_path),
                "summary": str(summary_path),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n" + summary.to_string(index=False), flush=True)
    print(f"\nWrote {results_path}\nWrote {summary_path}\nWrote {metadata_path}")


if __name__ == "__main__":
    main()
