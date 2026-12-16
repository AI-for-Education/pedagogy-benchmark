"""The configs shared by every benchmark repo, downloaded from GCS to the repo root.

    models.csv           model metadata: provider, open weights, size, prices, ...
    providers.csv        provider colours and logos
    custom_models.yaml   how fdllm calls each model (register_models)

They live in the public bucket gs://fab-open-configs (anonymous reads over HTTPS),
published from the fab-benchmarks-configs repo. The local copies at the repo root are
gitignored: never edit them, they are overwritten on the next sync.

    from cdpk.shared_configs import register_custom_models, shared_config_path

    register_custom_models()                          # fdllm knows every model
    models_df = pd.read_csv(shared_config_path("models.csv"))

The first call in a process downloads all three files, rewriting a local copy only when
it differs. There is no fallback: if the bucket can't be reached, the error is raised,
so a run never uses a stale local copy or another version of these files.

Same module as LLM_benchmark's src/shared_configs.py: keep the two in sync.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHARED_CONFIG_URL = "https://storage.googleapis.com/fab-open-configs"
SHARED_CONFIGS = ("models.csv", "providers.csv", "custom_models.yaml")

_synced = False


def sync_shared_configs(*, force: bool = False) -> None:
    """Download SHARED_CONFIGS to the repo root, once per process unless force=True.

    Raises if any file can't be downloaded.
    """
    global _synced
    if _synced and not force:
        return
    for name in SHARED_CONFIGS:
        path = ROOT / name
        url = f"{SHARED_CONFIG_URL}/{name}"
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                remote = response.read()
        except Exception as e:
            raise RuntimeError(f"cannot download {url}: {e}") from e
        if path.exists() and path.read_bytes() == remote:
            continue
        print(f"{name}: {'updated' if path.exists() else 'downloaded'} from {SHARED_CONFIG_URL}/")
        path.write_bytes(remote)
    _synced = True


def shared_config_path(name: str) -> Path:
    """Local path of one shared config, synced from GCS first."""
    if name not in SHARED_CONFIGS:
        raise ValueError(f"{name!r} is not a shared config; one of {SHARED_CONFIGS}")
    sync_shared_configs()
    return ROOT / name


def register_custom_models() -> None:
    """Register custom_models.yaml with fdllm, so every model in it can be called."""
    from fdllm.sysutils import register_models

    register_models(shared_config_path("custom_models.yaml"))
