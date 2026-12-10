"""
Tanisha Deka, Yuktha Pereddy, Shripad Guntur
CSE 163
Autumn 2026
Final Project - Research Questions 1 through 4

Preserves each analysis's original calculations, data sources, and plots.
Run with python RQ.py. Importing does not load data.
RQ1-RQ3 use helpers from EDA/merged_eda_project_2.py.
"""

import math
from itertools import combinations
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, kruskal, mannwhitneyu
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"

# Support direct execution from VS Code or another working directory.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Research Question 1


RQ1_INCOME_ORDER = [
    'Poor/Negative',
    'Near Poor',
    'Low Income',
    'Middle Income',
    'High Income'
]


def prepare_rq1_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    Prepares the merged MEPS adult diabetes dataset for Research Question 1
    by adding readable income labels, dropping rows with missing spending or
    income values, and computing the out-of-pocket expenditure share for
    individuals with positive total expenditures.
    """
    from EDA.merged_eda_project_2 import add_income_labels

    cols = ['DUPERSID', 'POVCAT24', 'TOTEXP24', 'TOTSLF24', 'PERWT24F']
    df = data[cols].dropna().copy()
    df = df[(df['TOTEXP24'] >= 0) & (df['TOTSLF24'] >= 0)]
    df = add_income_labels(df)

    df['OOP_Share'] = np.where(
        df['TOTEXP24'] > 0,
        df['TOTSLF24'] / df['TOTEXP24'],
        np.nan
    )
    return df


def compute_weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    """
    Computes the survey-weighted mean of a numeric Series, ignoring NaNs.
    """
    valid = values.notna() & weights.notna()
    if valid.sum() == 0:
        return float('nan')
    return float(np.average(values[valid], weights=weights[valid]))


def summarize_expenditures_by_income(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes unweighted and survey-weighted summary statistics (mean, median,
    and mean out-of-pocket share among positive spenders) for total and
    out-of-pocket annual healthcare expenditures across income categories.
    """
    rows = []
    for category in RQ1_INCOME_ORDER:
        sub = df[df['Income Category'] == category]
        pos = sub[sub['TOTEXP24'] > 0]

        rows.append({
            'Income Category': category,
            'Sample Size (n)': len(sub),
            'Mean Total Exp ($)': sub['TOTEXP24'].mean(),
            'Weighted Mean Total Exp ($)': compute_weighted_mean(
                sub['TOTEXP24'], sub['PERWT24F']
            ),
            'Median Total Exp ($)': sub['TOTEXP24'].median(),
            'Mean OOP Exp ($)': sub['TOTSLF24'].mean(),
            'Weighted Mean OOP Exp ($)': compute_weighted_mean(
                sub['TOTSLF24'], sub['PERWT24F']
            ),
            'Median OOP Exp ($)': sub['TOTSLF24'].median(),
            'Mean OOP Share (%)': pos['OOP_Share'].mean() * 100,
            'Weighted OOP Share (%)': (
                compute_weighted_mean(pos['OOP_Share'], pos['PERWT24F']) * 100
            )
        })

    summary = pd.DataFrame(rows)
    print('\n--- RQ1: ANNUAL EXPENDITURES BY INCOME GROUP ---')
    print(summary.round(2).to_string(index=False))
    return summary


def run_rq1_hypothesis_tests(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """
    Performs Kruskal-Wallis tests across income groups for total expenditures,
    out-of-pocket expenditures, and out-of-pocket share, followed by pairwise
    Mann-Whitney U post-hoc tests with Bonferroni correction when significant.
    """
    metrics = {
        'Total Expenditures (TOTEXP24)': 'TOTEXP24',
        'Out-of-Pocket Expenditures (TOTSLF24)': 'TOTSLF24',
        'Out-of-Pocket Share (Positive Spenders)': 'OOP_Share'
    }
    results = {}

    for label, col in metrics.items():
        groups = [
            df.loc[df['Income Category'] == cat, col].dropna().values
            for cat in RQ1_INCOME_ORDER
        ]
        stat, p_val = kruskal(*groups)
        results[col] = {'kruskal_stat': float(stat), 'p_value': float(p_val)}

        print(f'\n--- Kruskal-Wallis Test: {label} ---')
        print(f'H-statistic = {stat:.4f}, p-value = {p_val:.4e}')

        if p_val < 0.05:
            pairs = list(combinations(RQ1_INCOME_ORDER, 2))
            alpha_corr = 0.05 / len(pairs)
            print(
                'Post-hoc Mann-Whitney U '
                f'(Bonferroni alpha = {alpha_corr:.4f}):'
            )
            for cat1, cat2 in pairs:
                g1 = df.loc[df['Income Category'] == cat1, col].dropna()
                g2 = df.loc[df['Income Category'] == cat2, col].dropna()
                _, pair_p = mannwhitneyu(g1, g2, alternative='two-sided')
                sig = '*' if pair_p < alpha_corr else 'ns'
                print(f'  {cat1} vs. {cat2}: p = {pair_p:.4e} ({sig})')

    return results


def plot_rq1_expenditure_bars(summary: pd.DataFrame, output_path: str) -> None:
    """
    Creates and saves a grouped bar chart comparing weighted mean annual
    total healthcare expenditures and out-of-pocket expenditures across
    income categories.
    """
    melted = summary.melt(
        id_vars='Income Category',
        value_vars=[
            'Weighted Mean Total Exp ($)',
            'Weighted Mean OOP Exp ($)'
        ],
        var_name='Expenditure Type',
        value_name='Amount ($)'
    )
    melted['Expenditure Type'] = melted['Expenditure Type'].replace({
        'Weighted Mean Total Exp ($)': 'Total Healthcare Expenditure',
        'Weighted Mean OOP Exp ($)': 'Out-of-Pocket Expenditure'
    })

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=melted,
        x='Income Category',
        y='Amount ($)',
        hue='Expenditure Type',
        order=RQ1_INCOME_ORDER,
        palette=['#2b5c8f', '#d95f02']
    )
    plt.title(
        'Weighted Mean Annual Healthcare Expenditures by Income Group '
        '(2024 MEPS)'
    )
    plt.xlabel('Family Income Relative to Federal Poverty Level')
    plt.ylabel('Weighted Mean Annual Expenditure ($)')
    plt.xticks(rotation=15)
    plt.legend(title='Spending Metric')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_rq1_oop_boxplot(df: pd.DataFrame, output_path: str) -> None:
    """
    Creates and saves a boxplot displaying the distribution of annual
    out-of-pocket healthcare expenditures across income groups (excluding
    extreme upper outliers above the 95th percentile for visual clarity).
    """
    upper_cap = df['TOTSLF24'].quantile(0.95)
    trimmed = df[df['TOTSLF24'] <= upper_cap]

    plt.figure(figsize=(10, 6))
    sns.boxplot(
        data=trimmed,
        x='Income Category',
        y='TOTSLF24',
        order=RQ1_INCOME_ORDER,
        palette='Blues',
        hue='Income Category',
        legend=False
    )
    plt.title(
        'Distribution of Annual Out-of-Pocket Healthcare Expenditures '
        'by Income Group (2024 MEPS)'
    )
    plt.xlabel('Family Income Relative to Federal Poverty Level')
    plt.ylabel('Annual Out-of-Pocket Expenditure ($)')
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def run_rq1() -> None:
    """
    Loads and merges MEPS HC-255 and HC-256 datasets, runs summary statistics
    and hypothesis tests for Research Question 1, and saves plots.
    """
    from EDA.merged_eda_project_2 import (
        H255_FILE,
        H256_FILE,
        create_merged_dataset,
    )

    h255 = pd.read_csv(PROJECT_ROOT / H255_FILE)
    h256 = pd.read_csv(PROJECT_ROOT / H256_FILE)
    merged = create_merged_dataset(h255, h256)

    rq1_df = prepare_rq1_data(merged)
    summary = summarize_expenditures_by_income(rq1_df)
    run_rq1_hypothesis_tests(rq1_df)

    plot_rq1_expenditure_bars(summary, 'rq1_expenditures_by_income.png')
    plot_rq1_oop_boxplot(rq1_df, 'rq1_oop_boxplot_by_income.png')


# Research Questions 2 and 3


RQ2_H255_FILE = DATASETS_DIR / "H255.csv"


RQ2_H256_FILE = DATASETS_DIR / "h256.csv"


NHIS22_FILE = DATASETS_DIR / "adult22.csv"


NHIS23_FILE = DATASETS_DIR / "adult23.csv"


def analyze_rq2(merged):
    """
    Analyzes whether out-of-pocket prescription spending
    differs across insurance groups.
    """
    from EDA.merged_eda_project_2 import add_insurance_labels

    data = add_insurance_labels(merged)

    insurance_order = [
        "Private",
        "Public Only",
        "Uninsured"
    ]

    print("\nRQ2: Prescription Spending by Insurance")
    print("---------------------------------------")

    summary = (
        data.groupby("Insurance")["RXSLF24"]
        .agg(["count", "mean", "median"])
        .reindex(insurance_order)
    )

    print("\nGroup Summary:")
    print(summary)

    groups = [
        data.loc[
            data["Insurance"] == insurance,
            "RXSLF24"
        ].dropna()
        for insurance in insurance_order
    ]

    statistic, p_value = kruskal(*groups)

    print("\nKruskal-Wallis Test")
    print("H statistic:", statistic)
    print("P-value:", p_value)

    if p_value < 0.05:
        print(
            "Conclusion: Out-of-pocket prescription spending "
            "differs significantly across insurance groups."
        )
    else:
        print(
            "Conclusion: There is not sufficient evidence that "
            "out-of-pocket prescription spending differs across "
            "insurance groups."
        )


def rq2_posthoc(merged):
    """
    Performs pairwise Mann-Whitney U tests following the
    Kruskal-Wallis test for RQ2.

    Bonferroni correction is applied because three pairwise
    comparisons are performed.
    """
    from EDA.merged_eda_project_2 import add_insurance_labels

    data = add_insurance_labels(merged)

    comparisons = [
        ("Private", "Public Only"),
        ("Private", "Uninsured"),
        ("Public Only", "Uninsured")
    ]

    print("\nRQ2 Pairwise Post-Hoc Comparisons")
    print("--------------------------------")

    for group1, group2 in comparisons:
        values1 = data.loc[
            data["Insurance"] == group1,
            "RXSLF24"
        ].dropna()

        values2 = data.loc[
            data["Insurance"] == group2,
            "RXSLF24"
        ].dropna()

        statistic, p_value = mannwhitneyu(
            values1,
            values2,
            alternative="two-sided"
        )

        adjusted_p = min(
            p_value * 3,
            1.0
        )

        print(f"\n{group1} vs. {group2}")
        print("U statistic:", statistic)
        print("Raw p-value:", p_value)
        print(
            "Bonferroni-adjusted p-value:",
            adjusted_p
        )

        if adjusted_p < 0.05:
            print(
                "Conclusion: Significant after "
                "Bonferroni correction."
            )
        else:
            print(
                "Conclusion: Not significant after "
                "Bonferroni correction."
            )


def plot_rq2_boxplot(merged):
    """
    Creates a boxplot of out-of-pocket prescription spending
    by insurance coverage.

    Outliers are hidden from the visualization for readability,
    but remain included in the statistical analysis.
    """
    from EDA.merged_eda_project_2 import add_insurance_labels

    data = add_insurance_labels(merged)

    insurance_order = [
        "Private",
        "Public Only",
        "Uninsured"
    ]

    groups = [
        data.loc[
            data["Insurance"] == insurance,
            "RXSLF24"
        ].dropna()
        for insurance in insurance_order
    ]

    plt.figure(figsize=(8, 5))

    plt.boxplot(
        groups,
        tick_labels=insurance_order,
        showfliers=False
    )

    plt.title(
        "Out-of-Pocket Prescription Spending "
        "by Insurance Coverage"
    )

    plt.xlabel(
        "Insurance Coverage"
    )

    plt.ylabel(
        "Annual Out-of-Pocket Prescription Spending ($)"
    )

    plt.tight_layout()

    plt.savefig(
        "rq2_prescription_spending_boxplot.png",
        dpi=300
    )

    plt.close()


def analyze_rq3(data, income_col, outcomes, year):
    """
    Performs Chi-square tests between income group and
    cost-related healthcare barriers.
    """
    print(f"\nRQ3: NHIS {year}")
    print("----------------")

    for outcome in outcomes:
        valid = data[
            [income_col, outcome]
        ].dropna()

        table = pd.crosstab(
            valid[income_col],
            valid[outcome]
        )

        chi2, p_value, dof, expected = (
            chi2_contingency(table)
        )

        print(f"\nOutcome: {outcome}")

        print("\nObserved Frequencies:")
        print(table)

        print("\nChi-square Statistic:", chi2)
        print("Degrees of Freedom:", dof)
        print("P-value:", p_value)

        print(
            "Minimum Expected Frequency:",
            expected.min()
        )

        if p_value < 0.05:
            print(
                "Conclusion: Income group and this "
                "affordability barrier are significantly "
                "associated."
            )
        else:
            print(
                "Conclusion: There is not sufficient evidence "
                "of an association between income group and "
                "this affordability barrier."
            )


def print_rq3_percentages(
    data,
    income_col,
    outcomes,
    year
):
    """
    Prints the percentage of adults reporting each
    healthcare affordability barrier by income group.

    Missing values remain excluded from the calculation.
    """
    print(f"\nNHIS {year} Barrier Percentages")
    print("--------------------------------")

    for outcome in outcomes:
        percentages = (
            data.groupby(
                income_col,
                observed=True
            )[outcome]
            .mean()
            * 100
        )

        print(f"\n{outcome}:")
        print(percentages)


def calculate_odds_ratios(
    data,
    income_col,
    outcome_col,
    high_group,
    year
):
    """
    Calculates odds ratios and 95% confidence intervals
    for each income group compared with the high-income group.
    """
    valid_data = data[
        [income_col, outcome_col]
    ].dropna()

    groups = [
        group
        for group in valid_data[income_col].unique()
        if group != high_group
    ]

    high = valid_data[
        valid_data[income_col] == high_group
    ]

    print(
        f"\nNHIS {year}: Odds Ratios for {outcome_col}"
    )

    print("----------------------------------------")

    for group in groups:
        current = valid_data[
            valid_data[income_col] == group
        ]

        a = (
            current[outcome_col] == 1
        ).sum()

        b = (
            current[outcome_col] == 0
        ).sum()

        c = (
            high[outcome_col] == 1
        ).sum()

        d = (
            high[outcome_col] == 0
        ).sum()

        # Continuity correction only if a cell is zero
        if 0 in [a, b, c, d]:
            a += 0.5
            b += 0.5
            c += 0.5
            d += 0.5

        odds_ratio = (
            a * d
        ) / (
            b * c
        )

        standard_error = math.sqrt(
            (1 / a)
            + (1 / b)
            + (1 / c)
            + (1 / d)
        )

        lower = math.exp(
            math.log(odds_ratio)
            - 1.96 * standard_error
        )

        upper = math.exp(
            math.log(odds_ratio)
            + 1.96 * standard_error
        )

        print(
            f"\n{group} vs. {high_group}"
        )

        print(
            "Odds Ratio:",
            odds_ratio
        )

        print(
            "95% CI:",
            lower,
            "to",
            upper
        )


def plot_rq3_2023(data):
    """
    Creates a grouped bar chart showing delayed and forgone
    medical care by income group for NHIS 2023.
    """
    income_order = [
        "Poor",
        "Low",
        "Middle",
        "High"
    ]

    summary = (
        data.groupby(
            "Income_Group",
            observed=True
        )[["Delayed_Care", "Forgone_Care"]]
        .mean()
        .reindex(income_order)
        * 100
    )

    ax = summary.plot(
        kind="bar",
        figsize=(8, 5)
    )

    ax.set_title(
        "Cost-Related Delayed and Forgone Medical Care "
        "by Income Level (2023 NHIS)"
    )

    ax.set_xlabel("Income Group")
    ax.set_ylabel("Adults Reporting Barrier (%)")

    ax.legend(
        [
            "Delayed Care",
            "Forgone Care"
        ]
    )

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        "rq3_2023_income_barriers.png",
        dpi=300
    )

    plt.close()


def run_rq2_rq3():
    """
    Runs final analyses for Research Questions 2 and 3.
    """
    from EDA.merged_eda_project_2 import (
        categorize_data,
        clean_data,
        clean_nhis_data,
        create_merged_dataset,
        filter_diabetes,
    )

    # RQ2: MEPS

    h255 = pd.read_csv(
        RQ2_H255_FILE
    )

    h256 = pd.read_csv(
        RQ2_H256_FILE
    )

    merged = create_merged_dataset(
        h255,
        h256
    )

    analyze_rq2(
        merged
    )

    rq2_posthoc(
        merged
    )

    plot_rq2_boxplot(
        merged
    )

    # RQ3: NHIS 2022

    nhis22 = pd.read_csv(
        NHIS22_FILE
    )

    nhis22 = clean_nhis_data(
        nhis22
    )

    analyze_rq3(
        nhis22,
        "INCOME_GROUP",
        [
            "MEDDL12M_A",
            "MEDNG12M_A"
        ],
        2022
    )

    # Create binary variables while preserving missing values.
    # 1 = reported barrier
    # 0 = did not report barrier
    # NaN = missing / invalid response

    nhis22_binary = nhis22.copy()

    nhis22_binary[
        "Delayed_Care"
    ] = nhis22_binary[
        "MEDDL12M_A"
    ].map(
        {
            1.0: 1.0,
            2.0: 0.0
        }
    )

    nhis22_binary[
        "Forgone_Care"
    ] = nhis22_binary[
        "MEDNG12M_A"
    ].map(
        {
            1.0: 1.0,
            2.0: 0.0
        }
    )

    print_rq3_percentages(
        nhis22_binary,
        "INCOME_GROUP",
        [
            "Delayed_Care",
            "Forgone_Care"
        ],
        2022
    )

    calculate_odds_ratios(
        nhis22_binary,
        "INCOME_GROUP",
        "Delayed_Care",
        "High Income (400%+)",
        2022
    )

    calculate_odds_ratios(
        nhis22_binary,
        "INCOME_GROUP",
        "Forgone_Care",
        "High Income (400%+)",
        2022
    )

    # RQ3: NHIS 2023

    nhis23 = pd.read_csv(
        NHIS23_FILE
    )

    nhis23 = filter_diabetes(
        nhis23
    )

    nhis23 = clean_data(
        nhis23
    )

    nhis23 = categorize_data(
        nhis23
    )

    analyze_rq3(
        nhis23,
        "Income_Group",
        [
            "Delayed_Care",
            "Forgone_Care"
        ],
        2023
    )

    print_rq3_percentages(
        nhis23,
        "Income_Group",
        [
            "Delayed_Care",
            "Forgone_Care"
        ],
        2023
    )

    calculate_odds_ratios(
        nhis23,
        "Income_Group",
        "Delayed_Care",
        "High",
        2023
    )

    calculate_odds_ratios(
        nhis23,
        "Income_Group",
        "Forgone_Care",
        "High",
        2023
    )
    plot_rq3_2023(nhis23)


# Research Question 4


CONDITIONS_FILE = DATASETS_DIR / "H255.xlsx"


PATIENTS_FILE = DATASETS_DIR / "h256.xlsx"


DIABETES_CODES = ["E08", "E09", "E10", "E11", "E13"]


RQ4_INCOME_ORDER = [
    "Poor",
    "Near Poor",
    "Low Income",
    "Middle Income",
    "High Income",
]


def load_data():
    """
    Loads the medical conditions and person-level MEPS datasets
    with the columns required for the expenditure analysis.
    Returns the conditions and patients DataFrames.
    """
    conditions = pd.read_excel(
        CONDITIONS_FILE, usecols=["DUPERSID", "ICD10CDX"]
    )

    patients = pd.read_excel(
        PATIENTS_FILE,
        usecols=[
            "DUPERSID",
            "DIABDX_M18",
            "AGE24X",
            "POVCAT24",
            "INSCOV24",
            "TOTEXP24",
            "TOTSLF24",
            "PERWT24F",
            "VARSTR",
            "VARPSU",
        ],
    )

    return conditions, patients


def explore_data(conditions, patients):
    """Print dimensions, columns, missing values, and diagnosis counts."""
    # Dimensions of datasets
    conditions_dimensions = conditions.shape
    patients_dimensions = patients.shape

    print(conditions_dimensions, patients_dimensions)

    # List of Columns
    print(conditions.columns.tolist())
    print(patients.columns.tolist())

    # Sum of missing values
    missing_values_conditions = conditions.isna().sum()
    missing_values_patients = patients.isna().sum()

    print("Missing Condition Values:", missing_values_conditions)
    print("Missing Patient Values:", missing_values_patients)

    # Value Counts
    print(patients["DIABDX_M18"].value_counts())


def filter_patients(patients):
    """Return adults reporting diabetes with positive survey weights."""
    filtered = patients[
        (patients["DIABDX_M18"] == 1)
        & (patients["AGE24X"] >= 18)
        & (patients["PERWT24F"] > 0)
    ]
    print(filtered.shape)
    return filtered


def filter_conditions(conditions):
    """Return one qualifying diabetes condition record per person."""
    filtered = conditions[conditions["ICD10CDX"].isin(DIABETES_CODES)]
    print(filtered.shape)
    print(filtered["DUPERSID"].nunique())
    print(filtered["ICD10CDX"].value_counts())
    unique = filtered.drop_duplicates(subset=["DUPERSID"])
    print(unique)
    return unique


def merge_datasets(filtered_data_patients, unique_conditions):
    """Join eligible patients to condition records and inspect the result."""
    merged_data = filtered_data_patients.merge(
        unique_conditions, on="DUPERSID", how="inner", validate="one_to_one"
    )
    print(merged_data)

    print(merged_data["DUPERSID"].nunique())
    print(merged_data.isna().sum())
    print(merged_data["POVCAT24"].value_counts())
    print(merged_data["INSCOV24"].value_counts())
    print(merged_data["TOTEXP24"].min())
    print(merged_data["TOTSLF24"].min())

    print(merged_data[["AGE24X", "TOTEXP24", "TOTSLF24"]].describe())
    return merged_data


def categorize_patients(merged_data):
    """Return a copy with age, income, and insurance group labels."""
    merged_data = merged_data.copy()
    merged_data["Age_Group"] = pd.cut(
        merged_data["AGE24X"],
        bins=[18, 44, 64, 85],
        labels=["Young Adults", "Middle Aged Adults", "Older Adults"],
        include_lowest=True,
    )
    print(merged_data["Age_Group"].value_counts())

    income_labels = {
        1: "Poor",
        2: "Near Poor",
        3: "Low Income",
        4: "Middle Income",
        5: "High Income",
    }
    insurance_labels = {
        1: "Private Insurance",
        2: "Public Insurance",
        3: "Uninsured",
    }
    merged_data["Income_Group"] = merged_data["POVCAT24"].map(income_labels)
    merged_data["Insurance_Group"] = merged_data["INSCOV24"].map(
        insurance_labels
    )
    print(merged_data["Income_Group"].value_counts())
    print(merged_data["Insurance_Group"].value_counts())
    return merged_data


def calculate_unweighted(merged_data, group_column):
    """Return unweighted expenditure means and counts by subgroup."""
    groups = merged_data.groupby([group_column, "Income_Group"], observed=True)
    spending = groups[["TOTEXP24", "TOTSLF24"]].mean()
    counts = groups.size()
    return spending, counts


def calculate_weighted(merged_data, group_column):
    """Return survey-weighted expenditure means and weight totals."""
    data = merged_data.copy()
    data["Weighted_Total_Expenditure"] = data["TOTEXP24"] * data["PERWT24F"]
    data["Weighted_Out_Of_Pocket_Expenditure"] = (
        data["TOTSLF24"] * data["PERWT24F"]
    )
    columns = [
        "Weighted_Total_Expenditure",
        "Weighted_Out_Of_Pocket_Expenditure",
        "PERWT24F",
    ]
    weighted = data.groupby([group_column, "Income_Group"], observed=True)[
        columns
    ].sum()
    weighted["Average_Total"] = (
        weighted["Weighted_Total_Expenditure"] / weighted["PERWT24F"]
    )
    weighted["Average_Out_Of_Pocket"] = (
        weighted["Weighted_Out_Of_Pocket_Expenditure"] / weighted["PERWT24F"]
    )
    return weighted


def plot_expenditure(weighted, group_column, outcome, title, ylabel, filename):
    """Save a grouped bar chart of weighted expenditure averages."""
    plot_data = weighted[outcome].unstack(level=group_column)
    plot_data = plot_data.reindex(RQ4_INCOME_ORDER)
    ax = plot_data.plot(kind="bar", figsize=(10, 6))
    ax.set_title(title)
    ax.set_xlabel("Income Group")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelrotation=0)
    ax.legend(title=group_column.replace("_", " "))
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)


def plot_age_spending_line(weighted_age):
    """
    Creates a line graph comparing weighted average
    out-of-pocket healthcare spending across income
    categories for different age groups.
    """
    plot_data = weighted_age["Average_Out_Of_Pocket"].unstack(
        level="Age_Group"
    )
    plot_data = plot_data.reindex(RQ4_INCOME_ORDER)
    ax = plot_data.plot(kind="line", marker="o", figsize=(10, 6))

    ax.set_title("Out-of-Pocket Healthcare Spending by Income and Age")
    ax.set_xlabel("Income Group")
    ax.set_ylabel("Weighted Average Out-of-Pocket Spending ($)")
    ax.legend(title="Age Group")
    ax.grid(True, alpha=0.3)

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig("income_age_oop_line.png", dpi=300)
    plt.close()


def validate_rq4_data(data):
    """
    Checks subgroup sample sizes, missing values,
    and extreme healthcare expenditure values.
    """
    print("\nRQ4 Validation: Income and Age Counts")
    print(pd.crosstab(data["Income_Group"], data["Age_Group"]))

    print("\nRQ4 Validation: Income and Insurance Counts")
    print(pd.crosstab(data["Income_Group"], data["Insurance_Group"]))

    for outcome in ["TOTEXP24", "TOTSLF24"]:
        print("\nValidating:", outcome)
        print("Missing values:", data[outcome].isna().sum())
        print("Negative values:", (data[outcome] < 0).sum())
        print("Zero values:", (data[outcome] == 0).sum())
        print("99th percentile:", data[outcome].quantile(0.99))
        print("Maximum:", data[outcome].max())


def compare_populations(filtered_data_patients, merged_data):
    """Print descriptive statistics before and after the inner join."""
    print("Population Before Merge:")
    columns = ["AGE24X", "TOTEXP24", "TOTSLF24"]
    print(filtered_data_patients[columns].describe())

    print("Population After Merge:")
    print(merged_data[["AGE24X", "TOTEXP24", "TOTSLF24"]].describe())


def test_rq4(data):
    """
    Tests whether income and healthcare spending
    relationships differ by age or insurance.
    """
    data = data.copy()

    for outcome in ["TOTEXP24", "TOTSLF24"]:
        data["Log_Spending"] = np.log1p(data[outcome])

        for group in ["Age_Group", "Insurance_Group"]:
            formula = f"Log_Spending ~ C(Income_Group) * C({group})"

            model = ols(formula, data=data).fit()
            results = anova_lm(model, typ=2)

            interaction = f"C(Income_Group):C({group})"
            p_value = results.loc[interaction, "PR(>F)"]

            print("\nRQ4 Statistical Test")
            print("Outcome:", outcome)
            print("Comparison:", group)
            print("Interaction p-value:", p_value)


def run_rq4():
    """Execute the complete RQ4 exploratory analysis."""
    conditions, patients = load_data()
    explore_data(conditions, patients)
    filtered_patients = filter_patients(patients)
    unique_conditions = filter_conditions(conditions)
    merged_data = merge_datasets(filtered_patients, unique_conditions)
    merged_data = categorize_patients(merged_data)
    validate_rq4_data(merged_data)

    age_spending, age_count = calculate_unweighted(merged_data, "Age_Group")
    insurance_spending, insurance_count = calculate_unweighted(
        merged_data, "Insurance_Group"
    )
    print(age_spending)
    print(insurance_spending)
    print(age_count)
    print(insurance_count)

    weighted_age = calculate_weighted(merged_data, "Age_Group")
    weighted_insurance = calculate_weighted(merged_data, "Insurance_Group")
    columns = ["Average_Total", "Average_Out_Of_Pocket"]
    print("Weighted Spending by Income and Age:")
    print(weighted_age[columns])
    print("Weighted Spending by Income and Insurance:")
    print(weighted_insurance[columns])

    for weighted, group, label, suffix in [
        (weighted_age, "Age_Group", "Age", "age"),
        (weighted_insurance, "Insurance_Group", "Insurance", "insurance"),
    ]:
        plot_expenditure(
            weighted,
            group,
            "Average_Total",
            f"Weighted Average Healthcare Expenditure by Income and {label}",
            "Average Healthcare Expenditure ($)",
            f"income_{suffix}_total.png",
        )
        plot_expenditure(
            weighted,
            group,
            "Average_Out_Of_Pocket",
            f"Weighted Out-of-Pocket Expenditure by Income and {label}",
            "Average Out-of-Pocket Expenditure ($)",
            f"income_{suffix}_oop.png",
        )

    compare_populations(filtered_patients, merged_data)
    plot_age_spending_line(weighted_age)
    test_rq4(merged_data)


def main():
    """Run each original analysis once, in research-question order."""
    run_rq1()
    run_rq2_rq3()
    run_rq4()


if __name__ == "__main__":
    main()
