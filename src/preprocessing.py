"""
Statistical normality testing, feature transformation, and IQR outlier removal module.
"""

import numpy as np
import pandas as pd
from scipy.stats import shapiro


# Perform the Shapiro-Wilk test to check whether features follow a normal distribution
def shapiro_test(df, columns):
    """
    Run the Shapiro-Wilk normality test on the specified feature columns.

    Args:
        df (pd.DataFrame): Input DataFrame.
        columns (list[str]): Feature column names to test.

    Returns:
        pd.DataFrame: Summary table with Feature, Statistic, P-value, and Normal flag.
    """
    result = list()

    for col in columns:
        stat, p = shapiro(df[col])

        result.append({
            "Feature": col,
            "Statistic": stat,
            "P-value": p,
            "Normal": "Yes" if p > 0.05 else "No"
        })

    return pd.DataFrame(result)


def apply_normality_transformation(dna_data, dna_data_copy, columns):
    """
    Test normality with Shapiro-Wilk and apply log1p transformation to non-normal features.

    Args:
        dna_data (pd.DataFrame): Primary DataFrame to transform.
        dna_data_copy (pd.DataFrame): Copy of original DataFrame used for the Shapiro-Wilk test.
        columns (list[str]): Numerical feature column names.

    Returns:
        pd.DataFrame: Transformed DataFrame.
    """
    # Perform the Shapiro-Wilk normality test
    shapiro_result = shapiro_test(dna_data_copy, columns)
    print(shapiro_result)

    # Apply log transformation to features that are not normally distributed
    for i, row in shapiro_result.iterrows():

        if row["P-value"] < 0.05:

            col = row["Feature"]

            print(
                col,
                "is not normally distributed because the p-value is less than 0.05. "
                "Reject H0 and accept H1. Applying log1p transformation for left-skewed data."
            )

            dna_data[col] = np.log1p(1 - dna_data[col])

    return dna_data


# Identify and remove outliers using the IQR method
def identifiy_and_remove_outlier(df):
    """
    Identify and remove numerical outliers across all numeric columns using the IQR method.

    Args:
        df (pd.DataFrame): Input DataFrame.

    Returns:
        pd.DataFrame: Cleaned DataFrame with outliers removed.
    """
    df_clean = df.copy()

    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns

    total_outliers = 0

    for col in numeric_cols:

        col_data = df_clean[col].dropna().values

        q25 = np.percentile(col_data, 25)
        q75 = np.percentile(col_data, 75)

        iqr = q75 - q25

        lower = q25 - 1.5 * iqr
        upper = q75 + 1.5 * iqr

        outliers = df_clean[(df_clean[col] < lower) | (df_clean[col] > upper)]
        n_outliers = len(outliers)

        print(f"{col} -> Outliers: {n_outliers}")

        total_outliers += n_outliers

        df_clean = df_clean[
            (df_clean[col] >= lower) &
            (df_clean[col] <= upper)
        ]

    print("\n======================")
    print(f"Total outliers detected: {total_outliers}")
    print(f"Shape before: {df.shape}")
    print(f"Shape after: {df_clean.shape}")
    print("======================\n")

    return df_clean
