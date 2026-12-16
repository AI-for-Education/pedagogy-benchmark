"""Resolve Gemini translation aliases and prices from the shared Fab registry."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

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
    registry_sha256: dict[str, str]


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_gemini_model(alias: str) -> GeminiModel:
    """Resolve one Google registry alias to its API model, thinking level and prices."""

    config_paths = {
        name: shared_config_path(name)
        for name in ("models.csv", "providers.csv", "custom_models.yaml")
    }
    registry = yaml.safe_load(
        config_paths["custom_models.yaml"].read_text(encoding="utf-8")
    )
    google = registry.get("Google", {})
    details = google.get("models", {}).get(alias)
    if details is None:
        raise ValueError(f"{alias!r} is not a Google model in the shared registry")
    api_model = details.get("Api_Model_Name", alias)
    thinking = details.get("Call_Args", {}).get("thinking_config", {})
    thinking_level = thinking.get("thinking_level")

    models = pd.read_csv(config_paths["models.csv"])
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
        registry_sha256={name: _sha256(path) for name, path in config_paths.items()},
    )
