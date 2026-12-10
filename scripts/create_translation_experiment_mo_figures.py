"""Create the Argon multilingual comparison figures for the full and Core300 sets.

The translated-language runs use the Gemini 4 Argon Low translations. English is
the untranslated reference. Scores are reconstructed per question from benchmark
caches so the Core300 figures use exactly the registered 300 question IDs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdpk.benchmark_answers import clean_answers, clean_resps
from cdpk.benchmark_constants import CACHE_GLOBAL_DIR, CACHE_LOCAL_DIR

sys.path.insert(0, str(ROOT / "scripts"))
from prepare_cdpk_dataset_multilingual import (  # noqa: E402
    DATASETS,
    FULL_DATASETS_DIR,
    category_slug,
    load_few_shot_positions,
)

OUT_DIR = ROOT / "data/results/figures/translation_experiment_mo"
CORE_IDS = ROOT / "data/final_300_original_question_indices.csv"

LANGUAGES = ["English", "Swahili", "Hausa", "Yoruba", "Luganda", "Nyankore"]
SPEAKERS = {
    "English": "1,457 M",
    "Swahili": "97 M",
    "Hausa": "94 M",
    "Yoruba": "50 M",
    "Luganda": "6 M",
    "Nyankore": "3 M",
}
MODELS = {
    "gemini-3.1-pro": "Gemini-3.1 Pro",
    "gemini-3-flash-preview": "Gemini-3 Flash",
    "gpt-5.2-2025-12-11-medium": "GPT-5.2 (Medium)",
    "gemma-3-27b": "Gemma-3 27B",
    "gemma-3-4b-it": "Gemma-3 4B",
}
COMMON_MODEL_LABELS = [
    "Gemini-3 Flash",
    "GPT-5.2 (Medium)",
    "Gemma-3 27B",
    "Gemma-3 4B",
]
OLD_COMMON_SCORES = {
    "Gemini-3 Flash": [90.3, 87.0, 81.0, 78.5, 69.4, 60.4],
    "GPT-5.2 (Medium)": [87.4, 81.6, 75.2, 68.2, 62.8, 51.4],
    "Gemma-3 27B": [73.0, 56.8, 47.1, 35.4, 33.3, 32.0],
    "Gemma-3 4B": [52.5, 33.9, 31.4, 26.9, 26.4, 26.3],
}
# The existing English baseline was cached under the provider's preview-era ID.
ENGLISH_CACHE_ALIASES = {"gemini-3.1-pro": "gemini-3.1-pro-preview"}


def reference_rows() -> dict[str, pd.DataFrame]:
    source = pd.read_csv(FULL_DATASETS_DIR / f"{DATASETS['cdpk']['english_file']}.csv")
    offset = DATASETS["cdpk"]["id_offset"]
    few_shot_ids = {
        offset + pos
        for positions in load_few_shot_positions("cdpk").values()
        for pos in positions
    }
    test = source.loc[~source["question_id"].isin(few_shot_ids)]
    return {
        category_slug(category): test.loc[
            test["category"] == category, ["question_id", "correct_answer"]
        ].reset_index(drop=True)
        for category in DATASETS["cdpk"]["categories"]
    }


def cache_path(language: str, category: str, model: str, translator: str = "argon4low") -> Path:
    if language == "English":
        slug = "English"
    elif translator == "original":
        slug = f"{language}_ep"
    else:
        slug = f"{language}_{translator}_ep"
    cache_model = ENGLISH_CACHE_ALIASES.get(model, model) if language == "English" else model
    relative = Path(f"CDPK_{slug}_{category}") / f"resps_{cache_model}.csv"
    for base in (CACHE_LOCAL_DIR, CACHE_GLOBAL_DIR):
        path = base / relative
        if path.exists():
            return path
    raise FileNotFoundError(relative)


def load_question_scores(translator: str = "argon4low") -> pd.DataFrame:
    refs = reference_rows()
    frames = []
    for language in LANGUAGES:
        for model, model_label in MODELS.items():
            if translator == "original" and model_label not in COMMON_MODEL_LABELS:
                continue
            for category, ref in refs.items():
                path = cache_path(language, category, model, translator)
                cache = pd.read_csv(path)
                if len(cache) != len(ref):
                    raise ValueError(f"{path}: found {len(cache)} rows; expected {len(ref)}")
                expected = ref["correct_answer"].astype(str).map(clean_answers)
                cached_answers = cache["answers"].astype(str).map(clean_answers)
                if not np.array_equal(expected.to_numpy(), cached_answers.to_numpy()):
                    raise ValueError(f"{path}: answer key does not align with English source")
                responses = cache["resps"].map(clean_resps)
                frames.append(pd.DataFrame({
                    "question_id": ref["question_id"].to_numpy(),
                    "language": language,
                    "model": model_label,
                    "correct": (responses == cached_answers).to_numpy(),
                }))
    return pd.concat(frames, ignore_index=True)


def score_table(rows: pd.DataFrame, core_ids: set[int] | None) -> pd.DataFrame:
    subset = rows if core_ids is None else rows.loc[rows["question_id"].isin(core_ids)]
    counts = subset.groupby(["model", "language"])["question_id"].count()
    expected = 899 if core_ids is None else 300
    if not (counts == expected).all():
        raise ValueError(f"Expected {expected} items per cell; got:\n{counts[counts != expected]}")
    return (
        subset.groupby(["model", "language"], as_index=False)["correct"]
        .mean()
        .assign(accuracy=lambda x: 100 * x.pop("correct"))
    )


def plot_heatmap(
    scores: pd.DataFrame,
    subset: str,
    out_dir: Path,
    *,
    model_order: list[str] | None = None,
    filename: str | None = None,
    descriptor: str | None = None,
) -> None:
    pivot = scores.pivot(index="model", columns="language", values="accuracy")
    pivot = pivot.reindex(index=model_order or list(MODELS.values()), columns=LANGUAGES)
    fig, ax = plt.subplots(figsize=(10.6, 5.45))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        vmin=35,
        vmax=85,
        linewidths=0.45,
        linecolor="#eeeeee",
        annot_kws={"fontsize": 10},
        cbar_kws={"label": "Accuracy (%)", "shrink": 0.88, "pad": 0.045},
        ax=ax,
    )
    subset_label = descriptor or ("Full benchmark (899 items)" if subset == "Full899" else "Core benchmark (300 items)")
    fig.suptitle(
        "AI Model Performance Across Languages\nValues represent accuracy (%)",
        fontsize=15,
        y=0.985,
    )
    fig.text(
        0.5,
        0.88,
        f"{subset_label} · Languages ordered by estimated number of speakers (grey values)",
        ha="center",
        color="#777777",
        style="italic",
        fontsize=9.5,
    )
    # Match the original graphic: languages below, speaker estimates in a
    # separate grey row above the heatmap.
    ax.set_xticklabels(LANGUAGES, rotation=0, fontsize=10)
    for x, language in enumerate(LANGUAGES):
        ax.text(
            x + 0.5,
            -0.16,
            SPEAKERS[language],
            ha="center",
            va="bottom",
            color="#777777",
            fontsize=9,
            clip_on=False,
        )
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)
    ax.set_xlabel("Language")
    ax.set_ylabel("Model")
    fig.subplots_adjust(left=0.22, right=0.91, bottom=0.13, top=0.79)
    stem = filename or f"model_language_heatmap_{subset.lower()}"
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_language_average(scores: pd.DataFrame, subset: str, out_dir: Path) -> None:
    average = scores.groupby("language")["accuracy"].mean().reindex(LANGUAGES)
    colors = plt.get_cmap("RdYlGn")((average.to_numpy() - 25) / 75)
    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    bars = ax.bar(LANGUAGES, average, color=colors, width=0.98, edgecolor="white")
    ax.set_ylim(25, 100)
    ax.set_title(
        f"How does AI pedagogy performance vary across languages? — {subset}",
        loc="left",
        fontsize=17,
        fontweight="bold",
        pad=42,
    )
    ax.text(
        0,
        1.08,
        "Average performance across the five evaluated models. Estimated speakers shown in grey.",
        transform=ax.transAxes,
        color="#666666",
        fontsize=10.5,
    )
    for bar, language, value in zip(bars, LANGUAGES, average):
        ax.text(bar.get_x() + bar.get_width() / 2, value / 2 + 12.5, f"{value:.1f}%",
                ha="center", va="center", fontsize=14, fontweight="bold",
                color="white" if value < 48 or value > 75 else "#222222")
        ax.text(bar.get_x() + bar.get_width() / 2, 101.2, SPEAKERS[language],
                ha="center", va="bottom", fontsize=10, color="#777777", clip_on=False)
    ax.set_ylabel("Accuracy (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_dir / f"average_performance_by_language_{subset.lower()}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"average_performance_by_language_{subset.lower()}.svg", bbox_inches="tight")
    plt.close(fig)


def comparison_board(
    old_path: Path,
    new_path: Path,
    out_path: Path,
    new_label: str,
    *,
    old_label: str = "OLDER RESULTS",
    board_title: str | None = None,
) -> None:
    """Place an original reference graphic and its regenerated counterpart side by side."""
    old = Image.open(old_path).convert("RGB")
    new = Image.open(new_path).convert("RGB")
    panel_height = 1050

    def fit(image: Image.Image) -> Image.Image:
        scale = panel_height / image.height
        return image.resize((round(image.width * scale), panel_height), Image.Resampling.LANCZOS)

    old, new = fit(old), fit(new)
    margin, gap = 50, 55
    header = 155 if board_title else 105
    canvas = Image.new(
        "RGB",
        (old.width + new.width + 2 * margin + gap, panel_height + header + margin),
        "white",
    )
    canvas.paste(old, (margin, header))
    canvas.paste(new, (margin + old.width + gap, header))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("Arial Bold.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    if board_title:
        title_box = draw.textbbox((0, 0), board_title, font=font)
        title_width = title_box[2] - title_box[0]
        draw.text(((canvas.width - title_width) / 2, 18), board_title, fill="#111111", font=font)
    label_y = 78 if board_title else 35
    labels = [(old_label, margin, old.width), (new_label, margin + old.width + gap, new.width)]
    for label, x, width in labels:
        box = draw.multiline_textbbox((0, 0), label, font=font, align="center", spacing=4)
        text_width = box[2] - box[0]
        draw.multiline_text(
            (x + (width - text_width) / 2, label_y),
            label,
            fill="#222222",
            font=font,
            align="center",
            spacing=4,
        )
    draw.line((margin + old.width + gap / 2, 20, margin + old.width + gap / 2, canvas.height - 20),
              fill="#dddddd", width=3)
    canvas.save(out_path, quality=95)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--old-heatmap", type=Path)
    parser.add_argument("--old-average", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_question_scores()
    core_ids = set(pd.read_csv(CORE_IDS)["original_question_id"].astype(int))
    if len(core_ids) != 300:
        raise ValueError(f"Expected 300 Core300 IDs; found {len(core_ids)}")

    combined = []
    for subset, ids in (("Full899", None), ("Core300", core_ids)):
        scores = score_table(rows, ids)
        scores.insert(0, "subset", subset)
        combined.append(scores)
        plot_heatmap(scores, subset, args.out_dir)
        plot_language_average(scores, subset, args.out_dir)

    all_scores = pd.concat(combined, ignore_index=True)
    all_scores.to_csv(args.out_dir / "argon_model_language_scores_full_and_core300.csv", index=False)
    averages = all_scores.groupby(["subset", "language"], as_index=False)["accuracy"].mean()
    averages.to_csv(args.out_dir / "argon_language_averages_full_and_core300.csv", index=False)
    # Like-for-like comparison: only model versions that are literally the
    # same in the older panel and the Argon-translated rerun.
    old_common = pd.DataFrame([
        {"model": model, "language": language, "accuracy": values[i]}
        for model, values in OLD_COMMON_SCORES.items()
        for i, language in enumerate(LANGUAGES)
    ])
    plot_heatmap(
        old_common,
        "OlderCommon4",
        args.out_dir,
        model_order=COMMON_MODEL_LABELS,
        filename="common4_heatmap_older_reported",
        descriptor="Full Pedagogy Benchmark (899 scored items)",
    )
    # Reconstruct the older Core300 values from the original-translation
    # caches, filtered by the same registered 300 IDs as the Argon rerun.
    old_core = score_table(load_question_scores("original"), core_ids)
    old_core = old_core.loc[old_core["model"].isin(COMMON_MODEL_LABELS)]
    plot_heatmap(
        old_core,
        "OlderCore300Common4",
        args.out_dir,
        model_order=COMMON_MODEL_LABELS,
        filename="common4_heatmap_older_core300",
        descriptor="Core300 Pedagogy Benchmark",
    )
    for subset in ("Full899", "Core300"):
        common = all_scores.loc[
            (all_scores["subset"] == subset) & all_scores["model"].isin(COMMON_MODEL_LABELS)
        ]
        descriptor = ("Full Pedagogy Benchmark (899 scored items)"
                      if subset == "Full899"
                      else "Core300 Pedagogy Benchmark")
        plot_heatmap(
            common,
            subset,
            args.out_dir,
            model_order=COMMON_MODEL_LABELS,
            filename=f"common4_heatmap_argon_{subset.lower()}",
            descriptor=descriptor,
        )
        old_panel = (args.out_dir / "common4_heatmap_older_reported.png" if subset == "Full899"
                     else args.out_dir / "common4_heatmap_older_core300.png")
        comparison_board(
            old_panel,
            args.out_dir / f"common4_heatmap_argon_{subset.lower()}.png",
            args.out_dir / f"exact_same_models_old_vs_argon_{subset.lower()}.png",
            "ARGON RESULTS\nGemini 4 Argon Low translations",
            old_label="OLDER RESULTS\nGemini 2.5 Flash translations",
            board_title=("Full Pedagogy Benchmark" if subset == "Full899"
                         else "Core300 Pedagogy Benchmark"),
        )
    if args.old_heatmap:
        for subset, label in (("full899", "ARGON TRANSLATIONS — FULL 899"),
                              ("core300", "ARGON TRANSLATIONS — CORE300")):
            comparison_board(
                args.old_heatmap,
                args.out_dir / f"model_language_heatmap_{subset}.png",
                args.out_dir / f"old_vs_argon_heatmap_{subset}.png",
                label,
            )
    if args.old_average:
        for subset, label in (("full899", "ARGON TRANSLATIONS — FULL 899"),
                              ("core300", "ARGON TRANSLATIONS — CORE300")):
            comparison_board(
                args.old_average,
                args.out_dir / f"average_performance_by_language_{subset}.png",
                args.out_dir / f"old_vs_argon_language_average_{subset}.png",
                label,
            )
    print(f"Wrote 4 figures (PNG + SVG) and 2 CSVs to {args.out_dir}")


if __name__ == "__main__":
    main()
