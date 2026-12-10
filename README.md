# Healthcare Affordability Among Adults With Diabetes

**CSE 163 — Autumn 2026**  
**Authors:** Tanisha Deka, Yuktha Pereddy, and Shripad Guntur

This project examines healthcare spending and cost-related barriers to care
among adults with diabetes. It uses 2024 Medical Expenditure Panel Survey
(MEPS) data and 2022–2023 National Health Interview Survey (NHIS) data.

The repository contains exploratory data analysis, final analyses for four
research questions, and separate tests using small synthetic datasets.

## Research questions

| Question | Analysis |
| --- | --- |
| RQ1 | How do total and out-of-pocket healthcare expenditures differ across income groups? |
| RQ2 | How does out-of-pocket prescription spending differ across insurance groups? |
| RQ3 | How is income associated with cost-related delayed and forgone medical care? |
| RQ4 | Does the relationship between income and healthcare spending differ by age or insurance coverage? |

RQ1, RQ2, and RQ4 use MEPS data. RQ3 uses NHIS data. The two surveys are
analyzed separately; their individual participants are not merged together.

## Repository structure

```text
CSE-Project-163/
├── EDA/
│   ├── merged_eda_project_2.py
│   └── merged_eda_project_testing.py
├── RQ_Final/
│   ├── RQ.py
│   └── RQ_Testing.py
├── datasets/
│   ├── H255.csv
│   ├── h256.csv
│   ├── H255.xlsx
│   ├── h256.xlsx
│   ├── adult22.csv
│   └── adult23.csv
├── .gitignore
└── README.md
```

- `EDA/merged_eda_project_2.py` contains the exploratory analysis and shared
  filtering, merging, cleaning, and labeling functions.
- `RQ_Final/RQ.py` runs the final RQ1–RQ4 analyses in order. It imports
  shared functions from `EDA/merged_eda_project_2.py`.
- Each testing file checks its corresponding analysis with synthetic data.
- `individual_analysis/` is ignored by Git and can hold local working files.

## Setup

Run the commands below from the repository root, `CSE-Project-163`.
Use the same Python environment for installation, analysis, and testing.
The project has been checked with Python 3.13 in an Anaconda environment.

Install the required packages if they are not already available:

```bash
python -m pip install pandas numpy matplotlib seaborn scipy statsmodels \
    openpyxl flake8
```

`openpyxl` is needed to read the Excel files. `flake8` is used for style
checks.

## Run the tests

The tests use synthetic pandas DataFrames and do not load the full MEPS or
NHIS files. Run them without Python's `-O` option, which disables assertions.

Run the final-analysis tests:

```bash
python -m RQ_Final.RQ_Testing
```

The final success message is `All merged RQ1-RQ4 tests passed!`. These tests
cover spending summaries, statistical output, selected plots, and RQ4
filtering, duplicate removal, merging, category boundaries, and known
weighted and unweighted means. RQ4 plot generation and ANOVA are not checked
by the supplied RQ4 unit test. The RQ2/RQ3 test plots use a temporary folder.

**Run the EDA tests before generating real-data figures.** They write four
synthetic PNGs to the current directory and can replace plots with the same
filenames. Running the exploratory analysis afterward regenerates those
figures from the real data.

Run the EDA tests:

```bash
python -m EDA.merged_eda_project_testing
```

The final success message is `All tests passed!`. The EDA tests check
filtering, missing-value handling, categorization, condition aggregation,
merging, labels, and plot creation.

Check the final-analysis files against the 79-character style limit:

```bash
python -m flake8 --max-line-length=79 RQ_Final
```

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

The MEPS condition and person files are merged using `DUPERSID`. The shared
merge helper reduces qualifying diabetes conditions to one record per
person and filters for eligible adults with positive survey weights.

The EDA and RQ1/RQ2 analyses read the MEPS CSV files; RQ4 reads the Excel
files. If preparing the MEPS CSV files yourself, export the corresponding
Excel data without changing the column headings or codes. Keep the CSV and
Excel versions consistent.

## Run the analyses

Run the final RQ1–RQ4 analysis:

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

## Making changes

Keep the `EDA/` and `RQ_Final/` folders together so the shared imports work.
When changing calculations or group definitions, update the corresponding
synthetic tests and rerun them before committing. Use the source links below
to check variable definitions and survey documentation.

[meps255]: https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-255&prfricon=yes
[meps256]: https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-256&prfricon=yes
[nhis22]: https://www.cdc.gov/nchs/nhis/documentation/2022-nhis.html
[nhis23]: https://www.cdc.gov/nchs/nhis/documentation/2023-nhis.html
