import pandas as pd

from cdpk.core300_source import build_translation_source


def test_translation_source_is_exactly_the_v2_evaluation_set() -> None:
    source = build_translation_source()

    assert len(source) == 321
    assert source["question_id"].nunique() == 321
    assert source["split"].value_counts().to_dict() == {"test": 300, "dev": 21}
    assert source.iloc[:21]["split"].eq("dev").all()
    assert source.iloc[21:]["split"].eq("test").all()


def test_translation_source_metadata_matches_existing_reviewed_release() -> None:
    source = build_translation_source().reset_index(drop=True)
    reviewed = pd.read_csv(
        "data/final/core300-human-reviewed-v1/kri/dev.csv",
        dtype=str,
        keep_default_na=False,
    )
    reviewed_test = pd.read_csv(
        "data/final/core300-human-reviewed-v1/kri/test.csv",
        dtype=str,
        keep_default_na=False,
    )
    reviewed = pd.concat([reviewed, reviewed_test], ignore_index=True)
    shared = [
        "question_id",
        "split",
        "correct_answer",
        "category",
        "pedagogical_subdomain",
        "age_group",
        "year",
        "secondary_category",
    ]

    assert source[shared].fillna("").astype(str).equals(
        reviewed[shared].fillna("").astype(str)
    )
