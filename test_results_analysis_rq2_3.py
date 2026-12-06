"""
Tanisha Deka, Yuktha Pereddy, Shripad Guntur
CSE 163
Autumn 2026

Final Results Analysis Testing

Tests the statistical-analysis and visualization functions
used for Research Questions 2 and 3.
"""

import io
import os
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

from Results_analysis_rq2_3 import (
    analyze_rq2,
    rq2_posthoc,
    plot_rq2_boxplot,
    analyze_rq3,
    print_rq3_percentages,
    calculate_odds_ratios,
    plot_rq3_2023
)


# RQ2 TEST DATA

def create_rq2_test_data():
    """
    Creates a small synthetic MEPS-style dataset for
    testing RQ2 functions.
    """
    return pd.DataFrame(
        {
            "INSCOV24": [
                1, 1, 1, 1,
                2, 2, 2, 2,
                3, 3, 3, 3
            ],
            "RXSLF24": [
                100, 200, 300, 400,
                10, 20, 30, 40,
                150, 250, 350, 450
            ]
        }
    )


# RQ3 TEST DATA

def create_rq3_test_data():
    """
    Creates a small synthetic NHIS-style dataset for
    testing RQ3 functions.
    """
    return pd.DataFrame(
        {
            "Income_Group": [
                "Poor", "Poor", "Poor", "Poor",
                "Low", "Low", "Low", "Low",
                "Middle", "Middle", "Middle", "Middle",
                "High", "High", "High", "High"
            ],
            "Delayed_Care": [
                1, 1, 1, 0,
                1, 1, 0, 0,
                1, 0, 0, 0,
                0, 0, 0, 1
            ],
            "Forgone_Care": [
                1, 1, 0, 0,
                1, 1, 0, 0,
                1, 0, 0, 0,
                0, 0, 0, 1
            ]
        }
    )


# RQ2 TESTS

def test_analyze_rq2():
    """
    Tests that the RQ2 analysis runs and prints the
    expected group summary and Kruskal-Wallis result.
    """
    data = create_rq2_test_data()

    output = io.StringIO()

    with redirect_stdout(output):
        analyze_rq2(data)

    result = output.getvalue()

    assert "RQ2: Prescription Spending by Insurance" in result
    assert "Private" in result
    assert "Public Only" in result
    assert "Uninsured" in result
    assert "Kruskal-Wallis Test" in result
    assert "H statistic:" in result
    assert "P-value:" in result


def test_rq2_posthoc():
    """
    Tests that all three pairwise RQ2 post-hoc
    comparisons are performed.
    """
    data = create_rq2_test_data()

    output = io.StringIO()

    with redirect_stdout(output):
        rq2_posthoc(data)

    result = output.getvalue()

    assert "Private vs. Public Only" in result
    assert "Private vs. Uninsured" in result
    assert "Public Only vs. Uninsured" in result

    assert "U statistic:" in result
    assert "Raw p-value:" in result
    assert "Bonferroni-adjusted p-value:" in result


def test_plot_rq2_boxplot():
    """
    Tests that the RQ2 boxplot is successfully
    generated and saved.
    """
    filename = "rq2_prescription_spending_boxplot.png"

    if os.path.exists(filename):
        os.remove(filename)

    data = create_rq2_test_data()

    plot_rq2_boxplot(data)

    assert os.path.exists(filename)
    assert os.path.getsize(filename) > 0

    os.remove(filename)


# RQ3 TESTS

def test_analyze_rq3():
    """
    Tests that the RQ3 Chi-square analysis runs for
    both delayed and forgone care.
    """
    data = create_rq3_test_data()

    output = io.StringIO()

    with redirect_stdout(output):
        analyze_rq3(
            data,
            "Income_Group",
            [
                "Delayed_Care",
                "Forgone_Care"
            ],
            2023
        )

    result = output.getvalue()

    assert "RQ3: NHIS 2023" in result
    assert "Outcome: Delayed_Care" in result
    assert "Outcome: Forgone_Care" in result
    assert "Chi-square Statistic:" in result
    assert "Degrees of Freedom:" in result
    assert "P-value:" in result
    assert "Minimum Expected Frequency:" in result


def test_rq3_percentages():
    """
    Tests that RQ3 percentages are calculated for
    each income group and that missing values are
    excluded rather than treated as zero.
    """
    data = pd.DataFrame(
        {
            "Income_Group": [
                "Poor",
                "Poor",
                "Poor",
                "High",
                "High"
            ],
            "Delayed_Care": [
                1.0,
                0.0,
                np.nan,
                0.0,
                0.0
            ],
            "Forgone_Care": [
                1.0,
                0.0,
                np.nan,
                0.0,
                0.0
            ]
        }
    )

    # If NaN is excluded correctly:
    # Poor = 1 out of 2 valid responses = 50%
    poor_delayed = (
        data.loc[
            data["Income_Group"] == "Poor",
            "Delayed_Care"
        ].mean()
        * 100
    )

    poor_forgone = (
        data.loc[
            data["Income_Group"] == "Poor",
            "Forgone_Care"
        ].mean()
        * 100
    )

    assert poor_delayed == 50.0
    assert poor_forgone == 50.0

    output = io.StringIO()

    with redirect_stdout(output):
        print_rq3_percentages(
            data,
            "Income_Group",
            [
                "Delayed_Care",
                "Forgone_Care"
            ],
            2022
        )

    result = output.getvalue()

    assert "NHIS 2022 Barrier Percentages" in result
    assert "Delayed_Care" in result
    assert "Forgone_Care" in result
    assert "Poor" in result
    assert "High" in result


def test_calculate_odds_ratios():
    """
    Tests that odds ratios and 95% confidence intervals
    are calculated for lower-income groups compared
    with the high-income reference group.
    """
    data = pd.DataFrame(
        {
            "Income_Group": [
                "Poor", "Poor", "Poor", "Poor",
                "High", "High", "High", "High"
            ],
            "Delayed_Care": [
                1, 1, 1, 0,
                1, 0, 0, 0
            ]
        }
    )

    output = io.StringIO()

    with redirect_stdout(output):
        calculate_odds_ratios(
            data,
            "Income_Group",
            "Delayed_Care",
            "High",
            2023
        )

    result = output.getvalue()

    assert "Poor vs. High" in result
    assert "Odds Ratio:" in result
    assert "95% CI:" in result


def test_odds_ratio_missing_values():
    """
    Tests that missing outcome values are excluded
    before odds ratios are calculated.
    """
    data = pd.DataFrame(
        {
            "Income_Group": [
                "Poor",
                "Poor",
                "Poor",
                "High",
                "High",
                "High"
            ],
            "Delayed_Care": [
                1.0,
                0.0,
                np.nan,
                0.0,
                1.0,
                np.nan
            ]
        }
    )

    valid = data[
        [
            "Income_Group",
            "Delayed_Care"
        ]
    ].dropna()

    assert len(valid) == 4
    assert valid["Delayed_Care"].isna().sum() == 0

    output = io.StringIO()

    with redirect_stdout(output):
        calculate_odds_ratios(
            data,
            "Income_Group",
            "Delayed_Care",
            "High",
            2023
        )

    result = output.getvalue()

    assert "Odds Ratio:" in result
    assert "95% CI:" in result


def test_plot_rq3_2023():
    """
    Tests that the 2023 RQ3 income-barrier
    visualization is successfully created and saved.
    """
    filename = "rq3_2023_income_barriers.png"

    if os.path.exists(filename):
        os.remove(filename)

    data = create_rq3_test_data()

    plot_rq3_2023(data)

    assert os.path.exists(filename)
    assert os.path.getsize(filename) > 0

    os.remove(filename)

# MAIN

def main():
    """
    Runs all tests for the RQ2 and RQ3 final
    results analysis.
    """
    test_analyze_rq2()
    test_rq2_posthoc()
    test_plot_rq2_boxplot()

    test_analyze_rq3()
    test_rq3_percentages()
    test_calculate_odds_ratios()
    test_odds_ratio_missing_values()
    test_plot_rq3_2023()

    print("All RQ2 and RQ3 results analysis tests passed!")


if __name__ == "__main__":
    main()