"""
Tanisha Deka, Yuktha Pereddy, Shripad Guntur
CSE 163
Autumn 2026
Research Question 1 Testing
Unit tests for rq1_analysis.py using small synthetic MEPS DataFrames to verify
data filtering, out-of-pocket share calculations (including zero-spending
edge cases), weighted averages, group summaries, and hypothesis tests.
"""
import math
import numpy as np
import pandas as pd

from rq1_analysis import (
    compute_weighted_mean,
    prepare_rq1_data,
    run_rq1_hypothesis_tests,
    summarize_expenditures_by_income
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
    assert cleaned.loc[cleaned['DUPERSID'] == 1, 'Income Category'].iloc[0] == (
        'Poor/Negative'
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
            2000, 2010, 2020
        ],
        'PERWT24F': [100.0] * 15
    })
    cleaned = prepare_rq1_data(df)
    results = run_rq1_hypothesis_tests(cleaned)

    assert results['TOTEXP24']['p_value'] < 0.05
    assert results['TOTSLF24']['p_value'] < 0.05


def main() -> None:
    """
    Runs all Research Question 1 unit tests.
    """
    test_prepare_rq1_data()
    test_compute_weighted_mean()
    test_summarize_expenditures_by_income()
    test_run_rq1_hypothesis_tests()
    print('All RQ1 tests passed successfully!')


if __name__ == '__main__':
    main()