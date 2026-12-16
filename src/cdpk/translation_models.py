"""Resolve Gemini translation aliases and prices from the shared Fab registry."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import yaml

from .shared_configs import shared_config_path


@dataclass(frozen=True)
class GeminiModel:
    alias: str
    api_model: str
    thinking_level: str | None
    input_price_usd_per_mtok: float
    output_price_usd_per_mtok: float


def resolve_gemini_model(alias: str) -> GeminiModel:
    """Resolve one Google registry alias to its API model, thinking level and prices."""

    registry = yaml.safe_load(
        shared_config_path("custom_models.yaml").read_text(encoding="utf-8")
    )
    google = registry.get("Google", {})
    details = google.get("models", {}).get(alias)
    if details is None:
        raise ValueError(f"{alias!r} is not a Google model in the shared registry")
    api_model = details.get("Api_Model_Name", alias)
    thinking = details.get("Call_Args", {}).get("thinking_config", {})
    thinking_level = thinking.get("thinking_level")

    models = pd.read_csv(shared_config_path("models.csv"))
    row = models.loc[models["model_id"] == alias]
    if len(row) != 1:
        raise ValueError(f"Expected one pricing row for {alias!r}; found {len(row)}")
    pricing = row.iloc[0]
    return GeminiModel(
        alias=alias,
        api_model=str(api_model),
        thinking_level=str(thinking_level) if thinking_level else None,
        input_price_usd_per_mtok=float(pricing["input_price_usd_per_mtok"]),
        output_price_usd_per_mtok=float(pricing["output_price_usd_per_mtok"]),
    )
