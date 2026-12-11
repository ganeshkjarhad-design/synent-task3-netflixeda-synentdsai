"""Automated tests for Task 3: Netflix Exploratory Data Analysis."""

from pathlib import Path
import sys

TASK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TASK_DIR / "src"))

from netflix_eda import (  # noqa: E402
    EXPECTED_COLUMNS,
    analyze_missing_and_duplicates,
    compute_eda_results,
    load_netflix_data,
    preprocess_netflix_data,
    run_pipeline,
)


def test_netflix_dataset_loads_correctly():
    df = load_netflix_data(TASK_DIR / "data" / "netflix_titles.csv")
    assert df.shape == (8807, 12)
    assert list(df.columns) == EXPECTED_COLUMNS


def test_missing_value_analysis_and_preprocessing():
    df = load_netflix_data(TASK_DIR / "data" / "netflix_titles.csv")
    audit = analyze_missing_and_duplicates(df)
    assert audit["missing_counts"]["director"] == 2634
    assert audit["missing_counts"]["country"] == 831
    assert audit["missing_counts"]["date_added"] == 10
    assert audit["duplicate_rows"] == 0

    clean_df = preprocess_netflix_data(df)
    # Missing date_added must remain NA, NOT assumed to be 0
    assert int(clean_df["year_added"].isna().sum()) == 10
    assert (clean_df["year_added"].dropna() > 2000).all()
    # The 3 misplaced duration values in rating should be recovered into duration
    assert int(clean_df["duration"].isna().sum()) == 0


def test_summary_stats_correlation_charts_and_report():
    results = run_pipeline(TASK_DIR)

    assert results["type_counts"]["Movie"] == 6131
    assert results["type_counts"]["TV Show"] == 2676
    assert results["top_countries"].index[0] == "United States"
    assert results["peak_added_year"] == 2019
    assert not results["num_summary"].empty
    assert "release_year" in results["corr_matrix"].columns

    expected_charts = [
        "movies_vs_tv_shows.png",
        "top_countries.png",
        "content_added_by_year.png",
        "top_genres.png",
        "release_year_distribution.png",
        "numeric_correlation_heatmap.png",
    ]
    for chart_name in expected_charts:
        chart_path = TASK_DIR / "charts" / chart_name
        assert chart_path.exists(), f"Missing chart: {chart_path}"
        assert chart_path.stat().st_size > 10_000

    report_path = TASK_DIR / "reports" / "netflix_eda_report.md"
    assert report_path.exists()
    text = report_path.read_text(encoding="utf-8")
    assert "8,807" in text
    assert "Data Limitations" in text
