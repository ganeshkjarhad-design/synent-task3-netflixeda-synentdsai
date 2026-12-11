# Netflix Movies and TV Shows – Exploratory Data Analysis

**Synent Technologies – Data Science Internship | Task 3**

---

## 1. Project Title
**Netflix Movies and TV Shows – Exploratory Data Analysis (EDA)**

## 2. Internship Task Number
**Task 3:** Exploratory Data Analysis (`synent-task3-netflixeda-synentdsai`)

## 3. Problem Statement
Streaming catalog datasets combine structured numeric attributes (`release_year`) with semi-structured text fields (`duration`, `date_added`, `country`, `listed_in`) and significant metadata gaps (`director`, `cast`, `country`). Extracting reliable catalog insights requires careful missing-value handling without fabricating zeros or running invalid correlations on categorical fields.

## 4. Objective
- Audit missing values, duplicate rows, and data anomalies in `data/netflix_titles.csv`.
- Handle missing values transparently without substituting zeros.
- Compute summary statistics and Pearson correlations strictly on valid numerical attributes.
- Analyze Movies vs. TV Shows, top producing countries, annual additions, top genres, and release-year trends.
- Generate clear charts and compile findings and data limitations in `reports/netflix_eda_report.md`.

## 5. Dataset Source
- **Official Source:** [Kaggle – Netflix Movies and TV Shows (`shivamb/netflix-shows`)](https://www.kaggle.com/datasets/shivamb/netflix-shows)
- **File:** `data/netflix_titles.csv` (`8,807` rows × `12` columns)

## 6. Dataset Description
| Column | Description |
|---|---|
| `show_id` | Unique title ID (`s1`–`s8807`) |
| `type` | `Movie` or `TV Show` |
| `title` | Title name |
| `director` | Director(s) |
| `cast` | Lead actors/actresses |
| `country` | Production country or countries |
| `date_added` | Date added to Netflix |
| `release_year` | Original release year (`1925`–`2021`) |
| `rating` | Maturity rating (`TV-MA`, `TV-14`, `PG-13`, etc.) |
| `duration` | Runtime in minutes (Movies) or number of seasons (TV Shows) |
| `listed_in` | Comma-separated genre/category tags |
| `description` | Short synopsis |

## 7. Tools and Technologies
- Python 3.11.9
- Pandas 2.2.3 & NumPy 2.4.6
- Matplotlib 3.11.2 & Seaborn 0.13.2
- Jupyter Notebook (`nbformat` / `nbclient`)
- Pytest 9.2.0

## 8. Folder Structure
```text
Task3_Netflix_EDA/
├── charts/
│   ├── content_added_by_year.png
│   ├── movies_vs_tv_shows.png
│   ├── numeric_correlation_heatmap.png
│   ├── release_year_distribution.png
│   ├── top_countries.png
│   └── top_genres.png
├── data/
│   └── netflix_titles.csv
├── notebooks/
│   └── Netflix_EDA.ipynb
├── reports/
│   ├── netflix_eda_report.md
│   └── testing_report.md
├── src/
│   └── netflix_eda.py
├── tests/
│   └── test_netflix_eda.py
├── .gitignore
├── README.md
└── requirements.txt
```

## 9. Implementation Steps
1. Loaded `data/netflix_titles.csv` (`8,807` rows × `12` columns) and audited missingness and duplicates (`0` exact duplicates).
2. Identified and corrected 3 Movie records (`s5542`, `s5795`, `s5814`) where durations (`74 min`, `84 min`, `66 min`) were misplaced in `rating`.
3. Labeled missing `director` (`2,634`), `cast` (`825`), `country` (`831`), and `rating` (`4` original + `3` shifted) as `'Unknown'`, while keeping missing `date_added` (`10`) as `NaT`/`<NA>`.
4. Separated `duration` into numerical `movie_duration_min` (Movies) and `tv_seasons` (TV Shows) and derived `release_to_added_lag`.
5. Computed descriptive statistics and Pearson correlations exclusively on numerical attributes.
6. Split comma-separated `country` and `listed_in` values to rank top countries (excluding `'Unknown'`) and top genres, and generated 6 charts.

## 10. Data Visualizations

### Movies vs. TV Shows
![Movies vs TV Shows](charts/movies_vs_tv_shows.png)

### Top 10 Countries
![Top Countries](charts/top_countries.png)

### Content Added by Year
![Content Added by Year](charts/content_added_by_year.png)

### Most Common Genres
![Top Genres](charts/top_genres.png)

### Release Year Distribution
![Release Year Distribution](charts/release_year_distribution.png)

### Numeric Correlation Heatmap
![Numeric Correlation Heatmap](charts/numeric_correlation_heatmap.png)

## 11. Actual Results
- **Catalog Split:** **6,131 Movies (69.62%)** vs. **2,676 TV Shows (30.38%)**
- **Peak Additions Year:** **2019** with **2,016** titles added (`8,797` valid dates; `10` missing)
- **Top 3 Countries (multi-country split):** United States (**3,690**), India (**1,046**), United Kingdom (**806**)
- **Top 3 Genres:** International Movies (**2,752**), Dramas (**2,427**), Comedies (**1,674**)
- **Movie Duration:** Mean **99.56 min** (median **98 min**) | **TV Shows:** Median **1 season** (**67.0%** single-season)
- **Strongest Numeric Correlation:** `release_year` vs. `release_to_added_lag` (**r = -0.984**)

## 12. Key Findings & Data Limitations
- Netflix's catalog in this snapshot is heavily weighted toward Movies (~70%) and recent releases (median release year `2017`).
- **Limitations:** `29.91%` of `director` values and `9.44%` of `country` values are missing; multi-country and multi-genre strings overlap when exploded; and the dataset only covers titles present up to September 2021 without viewership or removal data.

## 13. Conclusion
By handling missingness explicitly, separating Movie minutes from TV seasons, and keeping correlations strictly numerical, this EDA delivers an accurate portrait of Netflix's global catalog growth, genre mix, and geographic concentration.

## 14. Installation Instructions
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 15. How to Run the Notebook & Script
Run the EDA script directly:
```bash
python src/netflix_eda.py
```
Or open `notebooks/Netflix_EDA.ipynb` in Jupyter:
```bash
jupyter notebook notebooks/Netflix_EDA.ipynb
```

## 16. Testing Instructions
Run the automated Pytest suite from inside `Task3_Netflix_EDA/`:
```bash
python -m pytest tests -v
```
See `reports/testing_report.md` for full test results.

## 17. References
- Kaggle Netflix Shows Dataset: https://www.kaggle.com/datasets/shivamb/netflix-shows
- Pandas Documentation: https://pandas.pydata.org/docs/
- Matplotlib & Seaborn Documentation: https://seaborn.pydata.org/
