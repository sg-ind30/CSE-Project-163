"""
Tanisha Deka, Yuktha Pereddy, Shripad Guntur
CSE 163
Autumn 2026

Final Results Analysis Testing

Tests the statistical analysis and visualization functions
used for Research Questions 2 and 3.
"""

import io
import os
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from scipy.stats import kruskal

from Results_analysis_rq2_3 import (
    analyze_rq2,
    rq2_posthoc,
    plot_rq2_boxplot,
    analyze_rq3,
    print_rq3_percentages,
    calculate_odds_ratios,
    plot_rq3_2023
)


def main():
    """
    Runs tests for the RQ2 and RQ3 final results analysis.
    """

    # RQ2 synthetic test data

    rq2_data = pd.DataFrame(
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

    # Check that each insurance group has four observations.
    assert (rq2_data["INSCOV24"] == 1).sum() == 4
    assert (rq2_data["INSCOV24"] == 2).sum() == 4
    assert (rq2_data["INSCOV24"] == 3).sum() == 4

    # Check known medians in the synthetic dataset.
    private_median = rq2_data.loc[
        rq2_data["INSCOV24"] == 1,
        "RXSLF24"
    ].median()

    public_median = rq2_data.loc[
        rq2_data["INSCOV24"] == 2,
        "RXSLF24"
    ].median()

    uninsured_median = rq2_data.loc[
        rq2_data["INSCOV24"] == 3,
        "RXSLF24"
    ].median()

    assert private_median == 250.0
    assert public_median == 25.0
    assert uninsured_median == 300.0

    # Check that the Kruskal-Wallis calculation returns
    # a valid statistic and probability.
    private = rq2_data.loc[
        rq2_data["INSCOV24"] == 1,
        "RXSLF24"
    ]

    public = rq2_data.loc[
        rq2_data["INSCOV24"] == 2,
        "RXSLF24"
    ]

    uninsured = rq2_data.loc[
        rq2_data["INSCOV24"] == 3,
        "RXSLF24"
    ]

    statistic, p_value = kruskal(
        private,
        public,
        uninsured
    )

    assert statistic > 0
    assert 0 <= p_value <= 1

    # Test RQ2 analysis output.
    output = io.StringIO()

    with redirect_stdout(output):
        analyze_rq2(rq2_data)

    result = output.getvalue()

    assert "RQ2: Prescription Spending by Insurance" in result
    assert "Private" in result
    assert "Public Only" in result
    assert "Uninsured" in result
    assert "Kruskal-Wallis Test" in result
    assert "H statistic:" in result
    assert "P-value:" in result

    # Test all three RQ2 post-hoc comparisons.
    output = io.StringIO()

    with redirect_stdout(output):
        rq2_posthoc(rq2_data)

    result = output.getvalue()

    assert "Private vs. Public Only" in result
    assert "Private vs. Uninsured" in result
    assert "Public Only vs. Uninsured" in result

    assert result.count("U statistic:") == 3
    assert result.count("Raw p-value:") == 3
    assert result.count(
        "Bonferroni-adjusted p-value:"
    ) == 3

    # Test RQ2 figure creation.
    rq2_filename = (
        "rq2_prescription_spending_boxplot.png"
    )

    if os.path.exists(rq2_filename):
        os.remove(rq2_filename)

    plot_rq2_boxplot(rq2_data)

    assert os.path.exists(rq2_filename)
    assert os.path.getsize(rq2_filename) > 0

    os.remove(rq2_filename)

    # RQ3 synthetic test data

    rq3_data = pd.DataFrame(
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

    # Check that all four income groups are included.
    assert rq3_data["Income_Group"].nunique() == 4

    assert set(
        rq3_data["Income_Group"].unique()
    ) == {
        "Poor",
        "Low",
        "Middle",
        "High"
    }

    # Test RQ3 Chi-square output.
    output = io.StringIO()

    with redirect_stdout(output):
        analyze_rq3(
            rq3_data,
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
    assert result.count(
        "Chi-square Statistic:"
    ) == 2
    assert result.count(
        "Degrees of Freedom:"
    ) == 2
    assert result.count(
        "P-value:"
    ) == 2
    assert result.count(
        "Minimum Expected Frequency:"
    ) == 2

    # Test missing-value handling

    missing_data = pd.DataFrame(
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

    # The missing Poor response should be excluded.
    # There are two valid Poor responses:
    # one yes and one no, giving 50%.
    poor_delayed = (
        missing_data.loc[
            missing_data["Income_Group"] == "Poor",
            "Delayed_Care"
        ].mean()
        * 100
    )

    poor_forgone = (
        missing_data.loc[
            missing_data["Income_Group"] == "Poor",
            "Forgone_Care"
        ].mean()
        * 100
    )

    assert poor_delayed == 50.0
    assert poor_forgone == 50.0

    output = io.StringIO()

    with redirect_stdout(output):
        print_rq3_percentages(
            missing_data,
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

    # Test odds-ratio calculation

    odds_data = pd.DataFrame(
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

    # Poor group:
    # 3 yes, 1 no
    # High group:
    # 1 yes, 3 no
    # Expected odds ratio:
    # (3 * 3) / (1 * 1) = 9
    poor_yes = 3
    poor_no = 1
    high_yes = 1
    high_no = 3

    expected_odds_ratio = (
        poor_yes * high_no
    ) / (
        poor_no * high_yes
    )

    assert expected_odds_ratio == 9.0

    output = io.StringIO()

    with redirect_stdout(output):
        calculate_odds_ratios(
            odds_data,
            "Income_Group",
            "Delayed_Care",
            "High",
            2023
        )

    result = output.getvalue()

    assert "Poor vs. High" in result
    assert "Odds Ratio:" in result
    assert "9.0" in result
    assert "95% CI:" in result

    # Test missing values in odds-ratio calculation

    odds_missing_data = pd.DataFrame(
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

    valid = odds_missing_data[
        [
            "Income_Group",
            "Delayed_Care"
        ]
    ].dropna()

    assert len(valid) == 4
    assert valid[
        "Delayed_Care"
    ].isna().sum() == 0

    output = io.StringIO()

    with redirect_stdout(output):
        calculate_odds_ratios(
            odds_missing_data,
            "Income_Group",
            "Delayed_Care",
            "High",
            2023
        )

    result = output.getvalue()

    assert "Odds Ratio:" in result
    assert "95% CI:" in result

    # Test RQ3 visualization

    rq3_filename = (
        "rq3_2023_income_barriers.png"
    )

    if os.path.exists(rq3_filename):
        os.remove(rq3_filename)

    plot_rq3_2023(rq3_data)

    assert os.path.exists(rq3_filename)
    assert os.path.getsize(rq3_filename) > 0

    os.remove(rq3_filename)

    print(
        "All RQ2 and RQ3 results analysis "
        "tests passed!"
    )


if __name__ == "__main__":
    main()