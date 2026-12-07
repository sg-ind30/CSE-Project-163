# Name: Shripad Guntur
# CSE 163
# Autumn 2026
# Final Project - Research Question 4
# This code is intended to analyze the relationship
# between income and healthcare expenditures among adults
# with diabetes across different age groups and insurance coverage
# using the 2024 MEPS data.

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

CONDITIONS_FILE = "../datasets/H255.xlsx"
PATIENTS_FILE = "../datasets/H256.xlsx"

DIABETES_CODES = ["E08", "E09", "E10", "E11", "E13"]

INCOME_ORDER = [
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
    plot_data = plot_data.reindex(INCOME_ORDER)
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
    plot_data = plot_data.reindex(INCOME_ORDER)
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


def main():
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


def test():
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

    print("All EDA tests passed!")


if __name__ == "__main__":
    test()
    main()
