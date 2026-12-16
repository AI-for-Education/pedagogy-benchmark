from pathlib import Path

import pandas as pd

from cdpk import translation_models


def test_resolve_gemini_model_uses_registry_alias_and_pricing(
    tmp_path: Path, monkeypatch
) -> None:
    custom = tmp_path / "custom_models.yaml"
    custom.write_text(
        """Google:
  models:
    gemini-carbon-low:
      Api_Model_Name: models/gemini-carbon
      Call_Args:
        thinking_config: {thinking_level: low}
""",
        encoding="utf-8",
    )
    models = tmp_path / "models.csv"
    pd.DataFrame(
        [
            {
                "model_id": "gemini-carbon-low",
                "input_price_usd_per_mtok": 4.0,
                "output_price_usd_per_mtok": 20.0,
            }
        ]
    ).to_csv(models, index=False)
    monkeypatch.setattr(
        translation_models,
        "shared_config_path",
        lambda name: custom if name == "custom_models.yaml" else models,
    )

    resolved = translation_models.resolve_gemini_model("gemini-carbon-low")

    assert resolved.api_model == "models/gemini-carbon"
    assert resolved.thinking_level == "low"
    assert resolved.input_price_usd_per_mtok == 4.0
    assert resolved.output_price_usd_per_mtok == 20.0
    assert set(resolved.registry_sha256) == {
        "models.csv",
        "providers.csv",
        "custom_models.yaml",
    }
