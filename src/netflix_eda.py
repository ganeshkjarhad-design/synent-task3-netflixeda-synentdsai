"""
Task 3: Netflix Movies and TV Shows – Exploratory Data Analysis (EDA).

Loads the Netflix dataset, performs transparent missing-value handling
(without imputing zeros for missing fields), computes numerical summary
statistics and correlations, generates five core visualizations (plus a
numeric correlation heatmap), and writes a detailed markdown report.
"""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


EXPECTED_COLUMNS = [
    "show_id",
    "type",
    "title",
    "director",
    "cast",
    "country",
    "date_added",
    "release_year",
    "rating",
    "duration",
    "listed_in",
    "description",
]

NUMERIC_CORR_COLUMNS = [
    "release_year",
    "year_added",
    "release_to_added_lag",
    "movie_duration_min",
    "tv_seasons",
]


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Convert a DataFrame (including index) to a clean GitHub-flavored Markdown table."""
    cols = ["Metric", *[str(c) for c in df.columns]]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for idx, row in df.iterrows():
        vals = [str(idx), *[f"{v:.2f}" if isinstance(v, float) and not np.isnan(v) else str(v) for v in row]]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


def load_netflix_data(csv_path: Path | str) -> pd.DataFrame:
    """Load the Netflix CSV dataset and validate required columns."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Netflix dataset is missing expected columns: {missing_cols}")

    return df


def analyze_missing_and_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect missing values and duplicate rows without altering the raw DataFrame."""
    missing_counts = df.isnull().sum()
    missing_pct = (df.isnull().mean() * 100).round(2)
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_titles": int(df["title"].duplicated().sum()),
        "missing_counts": {col: int(cnt) for col, cnt in missing_counts.items()},
        "missing_pct": {col: float(pct) for col, pct in missing_pct.items()},
    }


def preprocess_netflix_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and prepare the Netflix dataset for EDA without fabricating zeros.

    - Fixes known CSV shift where 3 Movie durations ('66 min', '74 min', '84 min')
      were placed in the `rating` column while `duration` was NaN.
    - Fills missing categorical text fields (`director`, `cast`, `country`, `rating`)
      with `'Unknown'` so missingness remains explicit.
    - Parses `date_added` into datetime and extracts `year_added` (nullable Int64)
      so missing dates remain `<NA>` rather than `0`.
    - Separates `duration` into numeric `movie_duration_min` (for Movies) and
      `tv_seasons` (for TV Shows), keeping non-applicable/missing entries as NaN.
    """
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Fix misplaced duration strings in the rating column (e.g., "74 min")
    rating_is_duration = cleaned["rating"].astype(str).str.contains(r"^\d+\s+min$", regex=True, na=False)
    misplaced_mask = rating_is_duration & cleaned["duration"].isna()
    cleaned.loc[misplaced_mask, "duration"] = cleaned.loc[misplaced_mask, "rating"]
    cleaned.loc[misplaced_mask, "rating"] = np.nan

    # Fill missing categorical attributes explicitly with 'Unknown'
    for col in ["director", "cast", "country", "rating"]:
        cleaned[col] = cleaned[col].fillna("Unknown").astype(str).str.strip()

    # Parse date_added cleanly; leave unparseable/missing dates as NaT
    cleaned["date_added_parsed"] = pd.to_datetime(cleaned["date_added"].astype(str).str.strip(), errors="coerce")
    cleaned["year_added"] = cleaned["date_added_parsed"].dt.year.astype("Int64")
    cleaned["release_to_added_lag"] = (
        cleaned["year_added"].astype("float64") - cleaned["release_year"].astype("float64")
    )

    # Extract numeric duration separately for Movies (minutes) and TV Shows (seasons)
    is_movie = cleaned["type"] == "Movie"
    is_tv = cleaned["type"] == "TV Show"
    cleaned["movie_duration_min"] = np.where(
        is_movie,
        pd.to_numeric(cleaned["duration"].astype(str).str.extract(r"(\d+)")[0], errors="coerce"),
        np.nan,
    )
    cleaned["tv_seasons"] = np.where(
        is_tv,
        pd.to_numeric(cleaned["duration"].astype(str).str.extract(r"(\d+)")[0], errors="coerce"),
        np.nan,
    )
    return cleaned


def compute_eda_results(df: pd.DataFrame) -> dict[str, Any]:
    """Compute all core EDA metrics, breakdowns, and numerical correlations."""
    raw_audit = analyze_missing_and_duplicates(df)
    clean_df = preprocess_netflix_data(df)

    # Summary statistics on valid numerical columns only
    num_summary = clean_df[NUMERIC_CORR_COLUMNS].describe().round(2)

    # Pairwise correlation on valid numerical columns (drop cross-type all-NaN pairs safely)
    corr_cols = ["release_year", "year_added", "release_to_added_lag", "movie_duration_min", "tv_seasons"]
    corr_matrix = clean_df[corr_cols].corr(min_periods=30).round(3)

    type_counts = clean_df["type"].value_counts()

    # Explode multi-country entries, excluding 'Unknown' from ranking while counting it separately
    unknown_country_count = int((clean_df["country"] == "Unknown").sum())
    country_series = (
        clean_df.loc[clean_df["country"] != "Unknown", "country"]
        .str.split(",")
        .explode()
        .str.strip()
    )
    country_series = country_series[country_series != ""]
    top_countries = country_series.value_counts().head(10)

    # Content added by year (Movie vs TV Show)
    added_valid = clean_df.dropna(subset=["year_added"]).copy()
    added_valid["year_added_int"] = added_valid["year_added"].astype(int)
    content_by_year = (
        added_valid.groupby(["year_added_int", "type"]).size().unstack(fill_value=0).sort_index()
    )
    total_by_year = added_valid["year_added_int"].value_counts().sort_index()
    peak_added_year = int(total_by_year.idxmax())
    peak_added_count = int(total_by_year.max())

    # Popular genres (split listed_in)
    genre_series = clean_df["listed_in"].str.split(",").explode().str.strip()
    top_genres = genre_series.value_counts().head(10)

    # Top ratings
    top_ratings = clean_df["rating"].value_counts().head(10)

    return {
        "raw_audit": raw_audit,
        "clean_df": clean_df,
        "num_summary": num_summary,
        "corr_matrix": corr_matrix,
        "type_counts": type_counts,
        "unknown_country_count": unknown_country_count,
        "top_countries": top_countries,
        "content_by_year": content_by_year,
        "total_by_year": total_by_year,
        "peak_added_year": peak_added_year,
        "peak_added_count": peak_added_count,
        "top_genres": top_genres,
        "top_ratings": top_ratings,
    }


def generate_charts(results: dict[str, Any], charts_dir: Path | str) -> list[Path]:
    """Generate and save all Netflix EDA visualizations."""
    sns.set_theme(style="whitegrid")
    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    clean_df = results["clean_df"]

    # 1. Movies vs TV Shows
    fig, ax = plt.subplots(figsize=(8, 5))
    type_counts = results["type_counts"]
    colors = ["#e50914", "#221f1f"]
    bars = ax.bar(type_counts.index, type_counts.values, color=colors, width=0.5, edgecolor="black")
    total = int(type_counts.sum())
    for bar in bars:
        height = bar.get_height()
        pct = height / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 90,
            f"{int(height):,} ({pct:.1f}%)",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_ylim(0, max(type_counts.values) * 1.15)
    ax.set_title("Netflix Catalog Composition: Movies vs. TV Shows", fontsize=14, fontweight="bold")
    ax.set_xlabel("Content Type")
    ax.set_ylabel("Number of Titles")
    p1 = out_dir / "movies_vs_tv_shows.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Top 10 Countries
    fig, ax = plt.subplots(figsize=(10, 6))
    top_c = results["top_countries"].sort_values(ascending=True)
    ax.barh(top_c.index, top_c.values, color="#e50914", alpha=0.88, edgecolor="black")
    for idx, val in enumerate(top_c.values):
        ax.text(val + 35, idx, f"{int(val):,}", va="center", fontsize=9.5)
    ax.set_xlim(0, max(top_c.values) * 1.12)
    ax.set_title("Top 10 Content-Producing Countries on Netflix (Excluding Unknown)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Title Appearances")
    ax.set_ylabel("Country")
    p2 = out_dir / "top_countries.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Content Added by Year
    fig, ax = plt.subplots(figsize=(11, 5.5))
    cby = results["content_by_year"]
    cby.plot(kind="line", marker="o", linewidth=2.4, color=["#e50914", "#221f1f"], ax=ax)
    ax.set_title("Netflix Titles Added by Year (Movies vs. TV Shows)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Year Added to Netflix")
    ax.set_ylabel("Number of Titles Added")
    ax.legend(title="Type")
    p3 = out_dir / "content_added_by_year.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Most Common Genres
    fig, ax = plt.subplots(figsize=(10, 6))
    top_g = results["top_genres"].sort_values(ascending=True)
    ax.barh(top_g.index, top_g.values, color="#2b2d42", edgecolor="black")
    for idx, val in enumerate(top_g.values):
        ax.text(val + 30, idx, f"{int(val):,}", va="center", fontsize=9.5)
    ax.set_xlim(0, max(top_g.values) * 1.12)
    ax.set_title("Top 10 Most Common Genres / Categories on Netflix", fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Titles")
    ax.set_ylabel("Genre / Category")
    p4 = out_dir / "top_genres.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Release Year Distribution (focusing on 1990-2021 for readability, noting full span)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    recent_df = clean_df[clean_df["release_year"] >= 1990]
    sns.histplot(
        data=recent_df,
        x="release_year",
        hue="type",
        multiple="stack",
        bins=32,
        palette={"Movie": "#e50914", "TV Show": "#221f1f"},
        ax=ax,
    )
    ax.set_title("Release Year Distribution of Netflix Titles (1990–2021)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Original Release Year")
    ax.set_ylabel("Number of Titles")
    p5 = out_dir / "release_year_distribution.png"
    fig.tight_layout()
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    saved_paths.append(p5)

    # 6. Numeric Correlation Heatmap (excluding movie_duration_min vs tv_seasons empty overlap)
    corr_subset = clean_df[["release_year", "year_added", "release_to_added_lag", "movie_duration_min", "tv_seasons"]].corr(min_periods=30)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr_subset, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Pearson Correlation Across Numerical Netflix Attributes", fontsize=13, fontweight="bold")
    p6 = out_dir / "numeric_correlation_heatmap.png"
    fig.tight_layout()
    fig.savefig(p6, dpi=300)
    plt.close(fig)
    saved_paths.append(p6)

    return saved_paths


def generate_eda_report(results: dict[str, Any], report_path: Path | str) -> Path:
    """Write the complete Netflix EDA report based strictly on observed metrics."""
    audit = results["raw_audit"]
    clean_df = results["clean_df"]
    type_counts = results["type_counts"]
    total_titles = int(type_counts.sum())
    movie_cnt = int(type_counts.get("Movie", 0))
    tv_cnt = int(type_counts.get("TV Show", 0))
    movie_pct = movie_cnt / total_titles * 100
    tv_pct = tv_cnt / total_titles * 100

    handling_strategies = {
        "director": "Labeled `'Unknown'` (retained all rows)",
        "cast": "Labeled `'Unknown'` (retained all rows)",
        "country": "Labeled `'Unknown'` (excluded from top-country ranking)",
        "date_added": "Parsed to datetime; missing left as `NaT`/`<NA>`",
        "rating": "Labeled `'Unknown'` after moving 3 shifted durations",
        "duration": "Recovered 3 shifted values from `rating` (0 remaining missing)",
    }
    missing_rows = "\n".join(
        f"| `{col}` | {cnt:,} | {audit['missing_pct'][col]:.2f}% | {handling_strategies.get(col, 'Retained explicitly')} |"
        for col, cnt in audit["missing_counts"].items()
        if cnt > 0
    )
    top_country_rows = "\n".join(
        f"| {i + 1} | {country} | {int(cnt):,} |"
        for i, (country, cnt) in enumerate(results["top_countries"].items())
    )
    top_genre_rows = "\n".join(
        f"| {i + 1} | {genre} | {int(cnt):,} |"
        for i, (genre, cnt) in enumerate(results["top_genres"].items())
    )

    num_table = _df_to_markdown(results["num_summary"])
    corr_table = _df_to_markdown(results["corr_matrix"])

    min_rel = int(clean_df["release_year"].min())
    max_rel = int(clean_df["release_year"].max())
    median_rel = int(clean_df["release_year"].median())
    mean_movie_dur = float(clean_df["movie_duration_min"].mean())
    median_movie_dur = float(clean_df["movie_duration_min"].median())
    median_tv_seasons = float(clean_df["tv_seasons"].median())
    one_season_pct = float((clean_df.loc[clean_df["type"] == "TV Show", "tv_seasons"] == 1).mean() * 100)
    lag_release_corr = float(results["corr_matrix"].loc["release_year", "release_to_added_lag"])

    report_text = f"""# Task 3: Netflix Movies and TV Shows – Exploratory Data Analysis Report

## 1. Dataset Overview
- **Source:** Kaggle (`shivamb/netflix-shows`) – `data/netflix_titles.csv`
- **Total Records:** {audit['rows']:,}
- **Total Columns:** {audit['columns']}
- **Exact Duplicate Rows:** {audit['duplicate_rows']}
- **Release Year Span:** {min_rel} to {max_rel} (median: {median_rel})

## 2. Missing Values Audit & Handling
Missing values were **never** assumed to be zero. Unfilled metadata remained explicitly labeled or nullable:
| Column | Missing Count | Missing % | Handling Strategy |
|---|---:|---:|---|
{missing_rows}
*(Note: 3 Movie rows—`s5542`, `s5795`, `s5814`—had durations `'74 min'`, `'84 min'`, and `'66 min'` misplaced in `rating` while `duration` was `NaN`; these were moved back to `duration` and their `rating` set to `'Unknown'`. Missing `director`, `cast`, `country`, and `rating` values were labeled `'Unknown'`; missing `date_added` values remained `NaT`/`<NA>`.)*

## 3. Summary Statistics (Numerical Columns)
{num_table}

## 4. Correlation Analysis (Valid Numerical Columns Only)
Categorical columns (`type`, `rating`, `country`, `listed_in`) were excluded from Pearson correlation so no meaningless correlations were computed.
{corr_table}

*(Note: `movie_duration_min` and `tv_seasons` apply to disjoint subsets—Movies vs. TV Shows—so their cross-correlation is `NaN` by design.)*
- **Key Numerical Relationship:** `release_year` and `release_to_added_lag` (`year_added - release_year`) have a strong negative correlation (**r = {lag_release_corr:.3f}**), reflecting that older catalog titles wait many years before licensing onto Netflix, whereas recent releases are added quickly.

## 5. Core Findings
### 5.1 Movies vs. TV Shows
- **Movies:** **{movie_cnt:,}** titles (**{movie_pct:.2f}%**)
- **TV Shows:** **{tv_cnt:,}** titles (**{tv_pct:.2f}%**)
- Average movie duration is **{mean_movie_dur:.1f} minutes** (median **{median_movie_dur:.0f} min**), while TV Shows have a median of **{median_tv_seasons:.0f} season** (**{one_season_pct:.1f}%** of TV Shows have only 1 season).

### 5.2 Top 10 Countries (Multi-Country Credits Split; {results['unknown_country_count']:,} `'Unknown'` Excluded)
| Rank | Country | Title Appearances |
|---:|---|---:|
{top_country_rows}

### 5.3 Content Added by Year
- Valid `date_added` records: **{int(clean_df['year_added'].notna().sum()):,}** of {total_titles:,} ({int(clean_df['year_added'].isna().sum())} missing).
- Additions accelerated rapidly from 2015 onward, peaking in **{results['peak_added_year']}** with **{results['peak_added_count']:,}** titles added.

### 5.4 Top 10 Genres / Categories (Multi-Genre Tags Split)
| Rank | Genre / Category | Title Count |
|---:|---|---:|
{top_genre_rows}

## 6. Data Limitations
1. **Incomplete Metadata:** `director` is missing in **{audit['missing_counts']['director']:,}** records (**{audit['missing_pct']['director']:.2f}%**) and `country` is missing in **{audit['missing_counts']['country']:,}** records (**{audit['missing_pct']['country']:.2f}%**), especially among TV Shows and international titles.
2. **Multi-Value Comma-Separated Strings:** `country` and `listed_in` frequently list multiple values per title, so splitting them counts co-productions and multi-genre titles across each category rather than uniquely.
3. **Catalog Snapshot Bias:** The dataset reflects titles available up to September 2021 (not removed titles, viewership counts, or subscriber ratings).

## 7. Conclusion
Netflix's catalog in this snapshot is predominantly **Movies ({movie_pct:.1f}%)** over **TV Shows ({tv_pct:.1f}%)**, led overwhelmingly by **United States** and **India** productions and dominated by **International Movies**, **Dramas**, and **Comedies**. Catalog growth surged sharply between 2016 and **{results['peak_added_year']}**, while `release_year` shows a strong recency bias (median **{median_rel}**).
"""
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report_text, encoding="utf-8")
    return path


def run_pipeline(base_dir: Path | str = ".") -> dict[str, Any]:
    """Execute the full Task 3 Netflix EDA pipeline."""
    root = Path(base_dir)
    raw_df = load_netflix_data(root / "data" / "netflix_titles.csv")
    results = compute_eda_results(raw_df)
    charts = generate_charts(results, root / "charts")
    report = generate_eda_report(results, root / "reports" / "netflix_eda_report.md")
    results["charts"] = charts
    results["report"] = report
    return results


if __name__ == "__main__":
    res = run_pipeline(Path(__file__).resolve().parent.parent)
    print(
        f"Task 3 complete! Titles: {res['raw_audit']['rows']}, "
        f"Charts saved: {len(res['charts'])}, Peak added year: {res['peak_added_year']}"
    )
