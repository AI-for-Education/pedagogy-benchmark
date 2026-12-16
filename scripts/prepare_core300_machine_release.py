"""Convert a completed V2 Gemini translation into a Fab Bench release."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from cdpk.core300_source import TRANSLATION_SOURCE
from cdpk.gcs import download_gcs
from cdpk.machine_release import prepare_machine_language


def _local(value: str, staging: Path, name: str) -> Path:
    if value.startswith("gs://"):
        destination = staging / name
        download_gcs(value, destination)
        return destination
    return Path(value).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(TRANSLATION_SOURCE))
    parser.add_argument("--translation", required=True)
    parser.add_argument("--translation-manifest", required=True)
    parser.add_argument("--release-version", required=True)
    parser.add_argument("--language-code", required=True)
    parser.add_argument("--language-name", required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cdpk-core300-release-") as directory:
        staging = Path(directory)
        source = _local(args.source, staging, "english-source.csv")
        translation = _local(args.translation, staging, "translation.csv")
        translation_manifest = _local(
            args.translation_manifest, staging, "translation.manifest.json"
        )
        dev, test, release = prepare_machine_language(
            source_path=source,
            translation_path=translation,
            translation_manifest_path=translation_manifest,
            release_version=args.release_version,
            language_code=args.language_code,
            language_name=args.language_name,
        )
    print(f"Wrote {dev}")
    print(f"Wrote {test}")
    print(f"Updated draft release {release}")


if __name__ == "__main__":
    main()
