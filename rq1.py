"""
Tanisha Deka, Yuktha Pereddy, Shripad Guntur
CSE 163
Autumn 2026
Research Question 1 Analysis
Analyzes how annual total healthcare expenditures (TOTEXP24) and
out-of-pocket expenditures (TOTSLF24) differ across federal poverty
income groups (POVCAT24) among U.S. adults with diabetes using merged
2024 MEPS HC-255 and HC-256 data.
"""
from itertools import combinations
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kruskal, mannwhitneyu

from eda import (
    H255_FILE,
    H256_FILE,
    add_income_labels,
    create_merged_dataset
)

INCOME_ORDER = [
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
    for category in INCOME_ORDER:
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
            for cat in INCOME_ORDER
        ]
        stat, p_val = kruskal(*groups)
        results[col] = {'kruskal_stat': float(stat), 'p_value': float(p_val)}

        print(f'\n--- Kruskal-Wallis Test: {label} ---')
        print(f'H-statistic = {stat:.4f}, p-value = {p_val:.4e}')

        if p_val < 0.05:
            pairs = list(combinations(INCOME_ORDER, 2))
            alpha_corr = 0.05 / len(pairs)
            print(f'Post-hoc Mann-Whitney U (Bonferroni alpha = {alpha_corr:.4f}):')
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
        order=INCOME_ORDER,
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
        order=INCOME_ORDER,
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


def main() -> None:
    """
    Loads and merges MEPS HC-255 and HC-256 datasets, runs summary statistics
    and hypothesis tests for Research Question 1, and saves plots.
    """
    h255 = pd.read_csv(H255_FILE)
    h256 = pd.read_csv(H256_FILE)
    merged = create_merged_dataset(h255, h256)

    rq1_df = prepare_rq1_data(merged)
    summary = summarize_expenditures_by_income(rq1_df)
    run_rq1_hypothesis_tests(rq1_df)

    plot_rq1_expenditure_bars(summary, 'rq1_expenditures_by_income.png')
    plot_rq1_oop_boxplot(rq1_df, 'rq1_oop_boxplot_by_income.png')


if __name__ == '__main__':
    main()