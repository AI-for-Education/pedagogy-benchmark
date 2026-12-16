"""Download the shared Fab model registry from its public GCS bucket."""

from __future__ import annotations

import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SHARED_CONFIG_URL = "https://storage.googleapis.com/fab-open-configs"
SHARED_CONFIGS = ("models.csv", "providers.csv", "custom_models.yaml")

_synced = False


def sync_shared_configs(*, force: bool = False) -> None:
    """Refresh every shared config once per process, failing rather than using stale data."""

    global _synced
    if _synced and not force:
        return
    for name in SHARED_CONFIGS:
        path = ROOT / name
        url = f"{SHARED_CONFIG_URL}/{name}"
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                remote = response.read()
        except Exception as error:
            raise RuntimeError(f"cannot download {url}: {error}") from error
        if not path.exists() or path.read_bytes() != remote:
            print(
                f"{name}: {'updated' if path.exists() else 'downloaded'} "
                f"from {SHARED_CONFIG_URL}/"
            )
            path.write_bytes(remote)
    _synced = True


def shared_config_path(name: str) -> Path:
    """Return one freshly synced shared-config path."""

    if name not in SHARED_CONFIGS:
        raise ValueError(f"{name!r} is not a shared config; one of {SHARED_CONFIGS}")
    sync_shared_configs()
    return ROOT / name


def register_custom_models() -> None:
    """Register the shared model YAML with FDLLM for legacy callers."""

    from fdllm.sysutils import register_models

    register_models(shared_config_path("custom_models.yaml"))
