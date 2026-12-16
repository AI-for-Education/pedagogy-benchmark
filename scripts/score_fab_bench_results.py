"""Score a native Fab Bench CDPK Core300 experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from cdpk.benchmark_constants import ROOT
from cdpk.fab_bench_inputs import load_release
from cdpk.fab_bench_scoring import (
    category_summary,
    language_summary,
    score_experiment,
)


DEFAULT_RELEASE = ROOT / "configs/releases/core300-human-reviewed-v1.yaml"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    release = load_release(args.release)
    output_dir = args.output_dir or (
        ROOT / "build/fab-bench" / release.version / "scores"
    )
    scored = score_experiment(args.experiment, args.release)
    languages = language_summary(scored)
    categories = category_summary(scored)

    display = languages.copy()
    display["accuracy"] = display["accuracy"].map(lambda value: f"{value:.2%}")
    print(display.to_string(index=False))

    output_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output_dir / "item_scores.csv", index=False)
    languages.to_csv(output_dir / "language_scores.csv", index=False)
    categories.to_csv(output_dir / "category_scores.csv", index=False)
    print(f"Wrote scores to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
