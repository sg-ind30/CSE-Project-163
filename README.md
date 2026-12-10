# Healthcare Affordability Among Adults With Diabetes

**CSE 163 — Autumn 2026**  
**Authors:** Tanisha Deka, Yuktha Pereddy, and Shripad Guntur

This project examines healthcare spending and cost-related barriers to care
among adults with diabetes. It uses 2024 Medical Expenditure Panel Survey
(MEPS) data and 2022–2023 National Health Interview Survey (NHIS) data.

This is a Python data-analysis project with three main parts: exploratory
data analysis in `EDA/`, final research-question analyses in `RQ_Final/`,
and tests using small synthetic datasets in `Testing/`. The analyses print
results to the terminal and generate figures from the survey files in
`datasets/`.

## Research questions

| Question | Analysis | Data |
| --- | --- | --- |
| RQ1 | How do total and out-of-pocket healthcare expenditures differ across income groups? | MEPS 2024 |
| RQ2 | How does out-of-pocket prescription spending differ across insurance groups? | MEPS 2024 |
| RQ3 | How is income associated with cost-related delayed and forgone medical care? | NHIS 2022 and 2023 |
| RQ4 | Does the relationship between income and healthcare spending differ by age or insurance coverage? | MEPS 2024 |

MEPS and NHIS participants are analyzed separately. NHIS 2022 and 2023 are
also processed separately rather than pooled into one dataset.

## Repository structure

```text
CSE-Project-163/
├── EDA/
│   └── merged_eda_project_2.py
├── RQ_Final/
│   └── RQ.py
├── Testing/
│   ├── merged_eda_project_testing.py
│   └── RQ_Testing.py
├── datasets/
│   ├── H255.csv
│   ├── h256.csv
│   ├── H255.xlsx
│   ├── h256.xlsx
│   ├── adult22.csv
│   └── adult23.csv
├── individual_analysis/              # Optional local scripts; Git-ignored
├── .gitignore
└── README.md
```

| Component | Responsibility |
| --- | --- |
| [EDA/merged_eda_project_2.py](EDA/merged_eda_project_2.py) | Runs NHIS 2023, merged MEPS, and NHIS 2022 exploration. Also provides reusable filtering, cleaning, merging, and labeling functions for the final analyses. |
| [RQ_Final/RQ.py](RQ_Final/RQ.py) | Runs RQ1, then RQ2/RQ3, then RQ4. RQ1–RQ3 import EDA helpers; RQ4 has its own preparation and analysis functions. |
| [Testing/merged_eda_project_testing.py](Testing/merged_eda_project_testing.py) | Checks the shared EDA functions and selected figures using synthetic data. |
| [Testing/RQ_Testing.py](Testing/RQ_Testing.py) | Checks the final analyses using synthetic data, including known weighted and unweighted results. |
| `datasets/` | Stores the source survey files read by the scripts. |
| `individual_analysis/` | Holds original contributor scripts and local working files, when present. It is ignored by Git and is not required to run the consolidated analyses. |

## Architecture and data flow

```mermaid
flowchart TD
    MEPSCSV["MEPS: H255.csv + h256.csv"] --> MEPSPrep["EDA helpers: condition aggregation and person merge"]
    NHIS["NHIS: adult22.csv / adult23.csv"] --> NHISPrep["EDA helpers: year-specific cleaning and categories"]
    MEPSPrep --> RQ12["RQ.py: RQ1 and RQ2"]
    NHISPrep --> RQ3["RQ.py: RQ3"]
    MEPSXLSX["MEPS: H255.xlsx + h256.xlsx"] --> RQ4["RQ.py: RQ4 preparation and analysis"]
    MEPSPrep --> EDA["EDA main: summaries and exploration"]
    NHISPrep --> EDA
    RQ12 --> Final["Terminal results + 9 final PNGs"]
    RQ3 --> Final
    RQ4 --> Final
    EDA --> Exploratory["Terminal summaries + 6 EDA PNGs"]
```

The scripts load source files into pandas DataFrames, prepare the relevant
population, calculate summaries and statistical tests, and save plots.
Cleaned datasets and summary tables are kept in memory; they are not
exported as intermediate files. The final runner calls shared preparation
functions directly, so running EDA first is optional.

### Data preparation

- **MEPS:** Both preparation paths select diabetes condition codes `E08`,
  `E09`, `E10`, `E11`, and `E13`, reduce condition records to one row per
  person, and join the condition and person files on `DUPERSID`. The joins
  validate a one-to-one relationship. Eligible participants have
  `AGE24X >= 18`, `DIABDX_M18 == 1`, and `PERWT24F > 0`.
- **NHIS 2023:** `filter_diabetes()`, `clean_data()`, and `categorize_data()`
  select adults reporting diabetes with positive `WTFA_A`, recode invalid
  responses as missing, and create income, age, insurance, and binary
  cost-barrier variables.
- **NHIS 2022:** `clean_nhis_data()` selects adults reporting diabetes,
  recodes nonresponse values, and creates income groups. This path does
  not apply the positive-weight filter used for NHIS 2023.

### Analysis methods

| Question | Main calculations |
| --- | --- |
| RQ1 | Weighted and unweighted spending summaries, out-of-pocket share among positive spenders, Kruskal–Wallis tests, and pairwise Mann–Whitney U tests with Bonferroni correction. |
| RQ2 | Prescription spending summaries by insurance, a Kruskal–Wallis test, and pairwise Mann–Whitney U tests with Bonferroni correction. |
| RQ3 | Cost-barrier percentages, chi-square tests, and odds ratios with 95% confidence intervals for each NHIS year. |
| RQ4 | Weighted and unweighted spending means by income and age/insurance, plus OLS models and type-II ANOVA for income interactions using `log1p` spending. |

## Setup

Run the commands below from the repository root, `CSE-Project-163`.
Use the same Python environment for installation, analysis, and testing.
The supplied tests have been checked with Python 3.13 in an Anaconda
environment. Dependencies are installed manually; the repository does not
include a requirements file.

Install the required packages if they are not already available:

```bash
python -m pip install pandas numpy matplotlib seaborn scipy statsmodels \
    openpyxl flake8
```

`openpyxl` is needed to read the Excel files. `flake8` is used for style
checks.

## Required data

Keep these files in `datasets/`, preserving their column names and survey
codes. Filenames are case-sensitive on some systems: use lowercase
`h256.csv` and `h256.xlsx`.

| Local files | Dataset and source |
| --- | --- |
| `H255.csv`, `H255.xlsx` | [MEPS HC-255: 2024 Medical Conditions File][meps255] |
| `h256.csv`, `h256.xlsx` | [MEPS HC-256: 2024 Full Year Consolidated Data File][meps256] |
| `adult22.csv` | [2022 NHIS Sample Adult data][nhis22] |
| `adult23.csv` | [2023 NHIS Sample Adult data][nhis23] |

The EDA and RQ1/RQ2 analyses read the MEPS CSV files; RQ4 reads the Excel
files. If preparing the MEPS CSV files yourself, export the corresponding
Excel data without changing the column headings or codes. Keep the CSV and
Excel versions consistent.

## Run the analyses

From the repository root, run the final RQ1–RQ4 analysis:

```bash
python -m RQ_Final.RQ
```

Run the exploratory analysis:

```bash
python -m EDA.merged_eda_project_2
```

Both commands print summaries and statistical results to the terminal and
save PNG figures in the current working directory. Running them from the
repository root places the figures there. The full analyses require the
datasets listed above; loading the Excel files may take some time.

The final runner resolves dataset paths relative to its source file. The
EDA runner uses paths relative to the current working directory, so run it
from the repository root. Both scripts use a `main()` guard: importing them
does not load survey data or run the full analysis.

## Run the tests

The tests use synthetic pandas DataFrames and do not load the full MEPS or
NHIS files. Run them without Python's `-O` option, which disables assertions.

Run the final-analysis tests from the repository root:

```bash
python -m Testing.RQ_Testing
```

You can also run `python Testing/RQ_Testing.py` from the repository root or
use VS Code's Code Runner on the file. The test runner locates the repository
from its own file path and imports `RQ_Final.RQ`, so direct execution works
from other working directories without setting `PYTHONPATH`.

The final success message is `All merged RQ1-RQ4 tests passed!`. These tests
cover spending summaries, statistical output, selected plots, and RQ4
filtering, duplicate removal, merging, category boundaries, and known
weighted and unweighted means. RQ4 plot generation and ANOVA are not checked
by the supplied RQ4 unit test. The RQ2/RQ3 test plots use a temporary folder.

**Run the EDA tests before generating real-data figures.** They write four
synthetic PNGs to the current directory and can replace plots with the same
filenames. Running the exploratory analysis afterward regenerates those
figures from the real data.

Run the EDA tests from the repository root:

```bash
python -m Testing.merged_eda_project_testing
```

The final success message is `All tests passed!`. The EDA tests check
filtering, missing-value handling, categorization, condition aggregation,
merging, labels, and plot creation. For a terminal-only environment, prefix
the command with `MPLBACKEND=Agg` on macOS/Linux.

Check the final analysis and its test runner against the 79-character style
limit:

```bash
python -m flake8 --max-line-length=79 RQ_Final/RQ.py Testing/RQ_Testing.py
```

## Generated figures

The final analysis produces nine figures:

```text
rq1_expenditures_by_income.png
rq1_oop_boxplot_by_income.png
rq2_prescription_spending_boxplot.png
rq3_2023_income_barriers.png
income_age_total.png
income_age_oop.png
income_insurance_total.png
income_insurance_oop.png
income_age_oop_line.png
```

The exploratory analysis produces six figures:

```text
nhis23_income_insurance_barriers.png
nhis23_age_prescription_barriers.png
nhis22_plot1_income_barriers.png
nhis22_plot2_insurance_rx.png
merged_out_of_pocket_by_insurance.png
merged_spending_by_income_insurance.png
```

## Interpreting the results

Spending summaries include survey-weighted means where implemented. The
Kruskal–Wallis, Mann–Whitney U, chi-square, odds-ratio, and RQ4 ANOVA
calculations do not incorporate the full complex survey design. Treat the
statistical tests as exploratory associations. They do not establish
causation.

RQ4 uses log-transformed spending for its interaction tests. Small subgroup
sizes and extreme spending values can affect the descriptive results.
MEPS income categories and the NHIS income brackets are defined separately,
so use each analysis's labels when comparing its groups.

## Making changes

Keep the `EDA/`, `RQ_Final/`, and `Testing/` folders in the layout above so
the shared imports work. Change reusable preparation logic in
`EDA/merged_eda_project_2.py`; change final research-question calculations
in `RQ_Final/RQ.py`, including the separate RQ4 preparation functions.
When changing calculations or group definitions, update the corresponding
synthetic tests in `Testing/` and rerun them before committing. Use the
consolidated entry points rather than local `individual_analysis/` scripts
to reproduce results. Use the source links below to check variable
definitions and survey documentation.

[meps255]: https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-255&prfricon=yes
[meps256]: https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-256&prfricon=yes
[nhis22]: https://www.cdc.gov/nchs/nhis/documentation/2022-nhis.html
[nhis23]: https://www.cdc.gov/nchs/nhis/documentation/2023-nhis.html
