"""Build native Fab Bench inputs for a CDPK Core300 release."""

from __future__ import annotations

import argparse
from pathlib import Path

from cdpk.benchmark_constants import ROOT
from cdpk.fab_bench_inputs import load_release, write_benchmark_inputs


DEFAULT_RELEASE = ROOT / "configs/releases/core300-human-reviewed-v1.yaml"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    release = load_release(args.release)
    output = args.output or (
        ROOT / "build/fab-bench" / release.version / "inputs.jsonl"
    )
    destination = write_benchmark_inputs(args.release, output)
    count = release.scored_items * len(release.languages)
    print(
        f"Wrote {count} inputs for {len(release.languages)} languages "
        f"to {destination.resolve()}"
    )


if __name__ == "__main__":
    main()
