"""
Tanisha Deka, Yuktha Pereddy, Shripad Guntur
CSE 163
Autumn 2026
Final Project - Research Questions 1 through 4 Testing

Tests RQ.py using small synthetic DataFrames.
Save beside RQ.py and run python RQ_Testing.py.
No MEPS or NHIS datasets are read. RQ1 and RQ2 use the actual labeling
helpers from EDA/merged_eda_project_2.py.
Plot tests run in a temporary directory and leave real figures untouched.
"""

import io
import math
import os
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal

if __package__:
    from .RQ import (
        analyze_rq2,
        analyze_rq3,
        calculate_odds_ratios,
        calculate_unweighted,
        calculate_weighted,
        categorize_patients,
        compute_weighted_mean,
        filter_conditions,
        filter_patients,
        merge_datasets,
        plot_rq2_boxplot,
        plot_rq3_2023,
        prepare_rq1_data,
        print_rq3_percentages,
        rq2_posthoc,
        run_rq1_hypothesis_tests,
        summarize_expenditures_by_income,
    )
else:
    from RQ import (
        analyze_rq2,
        analyze_rq3,
        calculate_odds_ratios,
        calculate_unweighted,
        calculate_weighted,
        categorize_patients,
        compute_weighted_mean,
        filter_conditions,
        filter_patients,
        merge_datasets,
        plot_rq2_boxplot,
        plot_rq3_2023,
        prepare_rq1_data,
        print_rq3_percentages,
        rq2_posthoc,
        run_rq1_hypothesis_tests,
        summarize_expenditures_by_income,
    )


def make_sample_meps_data() -> pd.DataFrame:
    """
    Creates a small synthetic MEPS DataFrame covering all five POVCAT24
    income categories, a zero-expenditure row, and a missing-value row.
    """
    return pd.DataFrame({
        'DUPERSID': [1, 2, 3, 4, 5, 6, 7],
        'POVCAT24': [1, 1, 2, 3, 4, 5, 5],
        'TOTEXP24': [1000.0, 0.0, 2000.0, 4000.0, 8000.0, 10000.0, np.nan],
        'TOTSLF24': [200.0, 0.0, 300.0, 400.0, 600.0, 500.0, 100.0],
        'PERWT24F': [100.0, 300.0, 200.0, 200.0, 200.0, 200.0, 200.0]
    })


def test_prepare_rq1_data() -> None:
    """
    Verifies that prepare_rq1_data drops missing rows, maps income labels,
    and avoids division-by-zero when TOTEXP24 is 0.
    """
    raw = make_sample_meps_data()
    cleaned = prepare_rq1_data(raw)

    # Row 7 has NaN TOTEXP24 and should be dropped
    assert len(cleaned) == 6
    assert 'Income Category' in cleaned.columns
    assert (
        cleaned.loc[cleaned['DUPERSID'] == 1, 'Income Category'].iloc[0]
        == 'Poor/Negative'
    )

    # Row 1: 200 / 1000 = 0.20; Row 2: TOTEXP24 == 0 -> OOP_Share must be NaN
    assert math.isclose(
        cleaned.loc[cleaned['DUPERSID'] == 1, 'OOP_Share'].iloc[0],
        0.20,
        rel_tol=1e-6
    )
    assert pd.isna(cleaned.loc[cleaned['DUPERSID'] == 2, 'OOP_Share'].iloc[0])


def test_compute_weighted_mean() -> None:
    """
    Verifies survey-weighted mean calculation and NaN handling.
    """
    values = pd.Series([100.0, 300.0, np.nan])
    weights = pd.Series([1.0, 3.0, 10.0])
    # (100*1 + 300*3) / (1 + 3) = 1000 / 4 = 250.0
    assert math.isclose(
        compute_weighted_mean(values, weights),
        250.0,
        rel_tol=1e-6
    )


def test_summarize_expenditures_by_income() -> None:
    """
    Verifies unweighted and weighted group statistics for Poor/Negative.
    """
    cleaned = prepare_rq1_data(make_sample_meps_data())
    summary = summarize_expenditures_by_income(cleaned)

    poor_row = summary[summary['Income Category'] == 'Poor/Negative'].iloc[0]
    assert poor_row['Sample Size (n)'] == 2
    # Unweighted mean of [1000, 0] = 500.0
    assert math.isclose(poor_row['Mean Total Exp ($)'], 500.0, rel_tol=1e-6)
    # Weighted mean: (1000*100 + 0*300) / 400 = 250.0
    assert math.isclose(
        poor_row['Weighted Mean Total Exp ($)'],
        250.0,
        rel_tol=1e-6
    )
    # Positive spenders only in Poor/Negative: Row 1 has 20% OOP share
    assert math.isclose(poor_row['Mean OOP Share (%)'], 20.0, rel_tol=1e-6)


def test_run_rq1_hypothesis_tests() -> None:
    """
    Verifies that Kruskal-Wallis tests detect clear differences across
    income groups when spending separates strongly by bracket.
    """
    df = pd.DataFrame({
        'DUPERSID': range(1, 16),
        'POVCAT24': [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
        'TOTEXP24': [
            100, 110, 120,
            1000, 1100, 1200,
            5000, 5100, 5200,
            10000, 10100, 10200,
            20000, 20100, 20200
        ],
        'TOTSLF24': [
            10, 11, 12,
            100, 110, 120,
            500, 510, 520,
            1000, 1010, 1020,
            4000, 4020, 4040
        ],
        'PERWT24F': [100.0] * 15
    })
    # The high-income group has a 20% OOP share; others have 10%.
    # Identical shares would make Kruskal-Wallis undefined.
    cleaned = prepare_rq1_data(df)
    results = run_rq1_hypothesis_tests(cleaned)

    assert results['TOTEXP24']['p_value'] < 0.05
    assert results['TOTSLF24']['p_value'] < 0.05


def test_rq1() -> None:
    """
    Runs all Research Question 1 unit tests.
    """
    test_prepare_rq1_data()
    test_compute_weighted_mean()
    test_summarize_expenditures_by_income()
    test_run_rq1_hypothesis_tests()
    print('All RQ1 tests passed successfully!')


def run_rq2_rq3_tests():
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

    plot_rq2_boxplot(rq2_data)

    assert os.path.exists(rq2_filename)
    assert os.path.getsize(rq2_filename) > 0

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

    plot_rq3_2023(rq3_data)

    assert os.path.exists(rq3_filename)
    assert os.path.getsize(rq3_filename) > 0

    print(
        "All RQ2 and RQ3 results analysis "
        "tests passed!"
    )


def test_rq4():
    """Check filtering, merging, grouping, and means using known data."""
    patients = pd.DataFrame(
        {
            "DUPERSID": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "DIABDX_M18": [1, 1, 1, 1, 1, 1, 2, 1, 1, 1],
            "AGE24X": [18, 44, 45, 64, 65, 85, 40, 17, 50, 30],
            "POVCAT24": [1, 1, 2, 3, 4, 5, 1, 2, 3, 1],
            "INSCOV24": [1, 1, 2, 3, 2, 1, 1, 2, 3, 1],
            "PERWT24F": [1, 3, 2, 1, 2, 1, 1, 1, 0, 1],
            "TOTEXP24": [100, 300, 500, 200, 400, 600, 0, 0, 0, 50],
            "TOTSLF24": [10, 30, 50, 20, 40, 60, 0, 0, 0, 5],
        }
    )
    conditions = pd.DataFrame(
        {
            "DUPERSID": [1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "ICD10CDX": [
                "E11",
                "E11",
                "E11",
                "E11",
                "E11",
                "E11",
                "E11",
                "E11",
                "E11",
                "E11",
                "I10",
            ],
        }
    )

    # Check eligibility and duplicate removal.
    filtered = filter_patients(patients)
    assert filtered["DUPERSID"].tolist() == [1, 2, 3, 4, 5, 6, 10]
    unique = filter_conditions(conditions)
    assert unique["DUPERSID"].tolist() == list(range(1, 10))

    # Check that the merge keeps only matching eligible participants.
    merged = merge_datasets(filtered, unique)
    assert merged["DUPERSID"].tolist() == [1, 2, 3, 4, 5, 6]
    assert merged["DUPERSID"].is_unique

    # Check age boundaries and demographic labels.
    data = categorize_patients(merged)
    assert data["Age_Group"].tolist() == [
        "Young Adults",
        "Young Adults",
        "Middle Aged Adults",
        "Middle Aged Adults",
        "Older Adults",
        "Older Adults",
    ]
    assert data["Income_Group"].tolist() == [
        "Poor",
        "Poor",
        "Near Poor",
        "Low Income",
        "Middle Income",
        "High Income",
    ]
    assert data["Insurance_Group"].tolist() == [
        "Private Insurance",
        "Private Insurance",
        "Public Insurance",
        "Uninsured",
        "Public Insurance",
        "Private Insurance",
    ]

    # Check both grouping methods against hand-calculated results.
    for column, group in [
        ("Age_Group", "Young Adults"),
        ("Insurance_Group", "Private Insurance"),
    ]:
        key = (group, "Poor")
        means, counts = calculate_unweighted(data, column)
        assert counts.loc[key] == 2
        assert counts.sum() == len(data)
        assert means.loc[key, "TOTEXP24"] == 200
        assert means.loc[key, "TOTSLF24"] == 20

        weighted = calculate_weighted(data, column)
        assert weighted.loc[key, "PERWT24F"] == 4
        assert weighted.loc[key, "Average_Total"] == 250
        assert weighted.loc[key, "Average_Out_Of_Pocket"] == 25

    print("All RQ4 tests passed!")


def test_rq2_rq3():
    """Run RQ2/RQ3 checks with their plots isolated from real output."""
    original_directory = os.getcwd()
    with TemporaryDirectory() as directory:
        try:
            os.chdir(directory)
            run_rq2_rq3_tests()
        finally:
            os.chdir(original_directory)


def main():
    """Run all supplied tests without running the real-data analysis."""
    plt.switch_backend("Agg")
    test_rq1()
    test_rq2_rq3()
    test_rq4()
    print("All merged RQ1-RQ4 tests passed!")


if __name__ == "__main__":
    main()
