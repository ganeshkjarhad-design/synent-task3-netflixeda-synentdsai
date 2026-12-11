# Task 3: Netflix Movies and TV Shows – Exploratory Data Analysis Report

## 1. Dataset Overview
- **Source:** Kaggle (`shivamb/netflix-shows`) – `data/netflix_titles.csv`
- **Total Records:** 8,807
- **Total Columns:** 12
- **Exact Duplicate Rows:** 0
- **Release Year Span:** 1925 to 2021 (median: 2017)

## 2. Missing Values Audit & Handling
Missing values were **never** assumed to be zero. Unfilled metadata remained explicitly labeled or nullable:
| Column | Missing Count | Missing % | Handling Strategy |
|---|---:|---:|---|
| `director` | 2,634 | 29.91% | Labeled `'Unknown'` (retained all rows) |
| `cast` | 825 | 9.37% | Labeled `'Unknown'` (retained all rows) |
| `country` | 831 | 9.44% | Labeled `'Unknown'` (excluded from top-country ranking) |
| `date_added` | 10 | 0.11% | Parsed to datetime; missing left as `NaT`/`<NA>` |
| `rating` | 4 | 0.05% | Labeled `'Unknown'` after moving 3 shifted durations |
| `duration` | 3 | 0.03% | Recovered 3 shifted values from `rating` (0 remaining missing) |
*(Note: 3 Movie rows—`s5542`, `s5795`, `s5814`—had durations `'74 min'`, `'84 min'`, and `'66 min'` misplaced in `rating` while `duration` was `NaN`; these were moved back to `duration` and their `rating` set to `'Unknown'`. Missing `director`, `cast`, `country`, and `rating` values were labeled `'Unknown'`; missing `date_added` values remained `NaT`/`<NA>`.)*

## 3. Summary Statistics (Numerical Columns)
| Metric | release_year | year_added | release_to_added_lag | movie_duration_min | tv_seasons |
| --- | --- | --- | --- | --- | --- |
| count | 8807.00 | 8797.00 | 8797.00 | 6131.00 | 2676.00 |
| mean | 2014.18 | 2018.87 | 4.69 | 99.56 | 1.76 |
| std | 8.82 | 1.57 | 8.79 | 28.29 | 1.58 |
| min | 1925.00 | 2008.00 | -3.00 | 3.00 | 1.00 |
| 25% | 2013.00 | 2018.00 | 0.00 | 87.00 | 1.00 |
| 50% | 2017.00 | 2019.00 | 1.00 | 98.00 | 1.00 |
| 75% | 2019.00 | 2020.00 | 5.00 | 114.00 | 2.00 |
| max | 2021.00 | 2021.00 | 93.00 | 312.00 | 17.00 |

## 4. Correlation Analysis (Valid Numerical Columns Only)
Categorical columns (`type`, `rating`, `country`, `listed_in`) were excluded from Pearson correlation so no meaningless correlations were computed.
| Metric | release_year | year_added | release_to_added_lag | movie_duration_min | tv_seasons |
| --- | --- | --- | --- | --- | --- |
| release_year | 1.00 | 0.11 | -0.98 | -0.21 | -0.09 |
| year_added | 0.11 | 1.00 | 0.07 | 0.12 | 0.04 |
| release_to_added_lag | -0.98 | 0.07 | 1.00 | 0.23 | 0.10 |
| movie_duration_min | -0.21 | 0.12 | 0.23 | 1.00 | nan |
| tv_seasons | -0.09 | 0.04 | 0.10 | nan | 1.00 |

*(Note: `movie_duration_min` and `tv_seasons` apply to disjoint subsets—Movies vs. TV Shows—so their cross-correlation is `NaN` by design.)*
- **Key Numerical Relationship:** `release_year` and `release_to_added_lag` (`year_added - release_year`) have a strong negative correlation (**r = -0.984**), reflecting that older catalog titles wait many years before licensing onto Netflix, whereas recent releases are added quickly.

## 5. Core Findings
### 5.1 Movies vs. TV Shows
- **Movies:** **6,131** titles (**69.62%**)
- **TV Shows:** **2,676** titles (**30.38%**)
- Average movie duration is **99.6 minutes** (median **98 min**), while TV Shows have a median of **1 season** (**67.0%** of TV Shows have only 1 season).

### 5.2 Top 10 Countries (Multi-Country Credits Split; 831 `'Unknown'` Excluded)
| Rank | Country | Title Appearances |
|---:|---|---:|
| 1 | United States | 3,690 |
| 2 | India | 1,046 |
| 3 | United Kingdom | 806 |
| 4 | Canada | 445 |
| 5 | France | 393 |
| 6 | Japan | 318 |
| 7 | Spain | 232 |
| 8 | South Korea | 231 |
| 9 | Germany | 226 |
| 10 | Mexico | 169 |

### 5.3 Content Added by Year
- Valid `date_added` records: **8,797** of 8,807 (10 missing).
- Additions accelerated rapidly from 2015 onward, peaking in **2019** with **2,016** titles added.

### 5.4 Top 10 Genres / Categories (Multi-Genre Tags Split)
| Rank | Genre / Category | Title Count |
|---:|---|---:|
| 1 | International Movies | 2,752 |
| 2 | Dramas | 2,427 |
| 3 | Comedies | 1,674 |
| 4 | International TV Shows | 1,351 |
| 5 | Documentaries | 869 |
| 6 | Action & Adventure | 859 |
| 7 | TV Dramas | 763 |
| 8 | Independent Movies | 756 |
| 9 | Children & Family Movies | 641 |
| 10 | Romantic Movies | 616 |

## 6. Data Limitations
1. **Incomplete Metadata:** `director` is missing in **2,634** records (**29.91%**) and `country` is missing in **831** records (**9.44%**), especially among TV Shows and international titles.
2. **Multi-Value Comma-Separated Strings:** `country` and `listed_in` frequently list multiple values per title, so splitting them counts co-productions and multi-genre titles across each category rather than uniquely.
3. **Catalog Snapshot Bias:** The dataset reflects titles available up to September 2021 (not removed titles, viewership counts, or subscriber ratings).

## 7. Conclusion
Netflix's catalog in this snapshot is predominantly **Movies (69.6%)** over **TV Shows (30.4%)**, led overwhelmingly by **United States** and **India** productions and dominated by **International Movies**, **Dramas**, and **Comedies**. Catalog growth surged sharply between 2016 and **2019**, while `release_year` shows a strong recency bias (median **2017**).
