# Testing Report – Task 3: Netflix Exploratory Data Analysis

- **Test Runner:** `pytest 9.2.0` (`Python 3.11.9`)
- **Command Run:** `python -m pytest Task3_Netflix_EDA/tests -v` (also verified in full workspace run: `10 passed in 4.93s`)
- **Notebook Verification:** `Netflix_EDA.ipynb` executed end-to-end (`17` cells, 0 errors)

## Test Cases Executed
| Test Case | Purpose | Result |
|---|---|---|
| `test_netflix_dataset_loads_correctly` | Verifies `data/netflix_titles.csv` loads `(8807, 12)` with all 12 expected columns | PASSED |
| `test_missing_value_analysis_and_preprocessing` | Verifies missing counts (`director=2634`, `country=831`, `date_added=10`), nullable `year_added` (missing not turned into 0), and recovery of 3 shifted duration entries | PASSED |
| `test_summary_stats_correlation_charts_and_report` | Verifies Movie/TV split (`6131`/`2676`), top country (`United States`), peak year (`2019`), numeric correlation matrix, all 6 charts, and `reports/netflix_eda_report.md` | PASSED |

**Status:** ALL 3 TESTS PASSED
