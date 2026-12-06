"""
Tanisha Deka, Yuktha Pereddy, Shripad Guntur
CSE 163
Autumn 2026

Final Results Analysis

Performs final statistical analysis for:
RQ2: Insurance coverage and out-of-pocket prescription spending.
RQ3: Income and cost-related healthcare barriers.
"""

import math

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import chi2_contingency, kruskal, mannwhitneyu

from merged_eda_project_2 import (
    create_merged_dataset,
    add_insurance_labels,
    clean_nhis_data,
    filter_diabetes,
    clean_data,
    categorize_data
)


# File paths

H255_FILE = "H255.csv"
H256_FILE = "h256.csv"
NHIS22_FILE = "adult22.csv"
NHIS23_FILE = "adult23.csv"


# RQ2

def analyze_rq2(merged):
    """
    Analyzes whether out-of-pocket prescription spending
    differs across insurance groups.
    """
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


# RQ3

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

# Main

def main():
    """
    Runs final analyses for Research Questions 2 and 3.
    """

    # RQ2: MEPS

    h255 = pd.read_csv(
        H255_FILE
    )

    h256 = pd.read_csv(
        H256_FILE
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


if __name__ == "__main__":
    main()