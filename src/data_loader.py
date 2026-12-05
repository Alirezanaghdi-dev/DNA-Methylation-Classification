"""
Data loading and initial statistical inspection module for the DNA Methylation dataset.
"""

import pandas as pd


def load_and_inspect_data(data_path):
    """
    Load the DNA methylation CSV dataset, inspect metadata, and print descriptive statistics.

    Args:
        data_path (str): Path to the input CSV dataset file.

    Returns:
        tuple: (dna_data, dna_data_copy) original DataFrame and a copy for statistical/EDA tasks.
    """
    # Load the DNA methylation dataset
    dna_data = pd.read_csv(data_path)

    # Display the first rows of the dataset
    print(dna_data.head().to_string())

    # Display dataset information
    print(dna_data.info())

    # Check for missing values
    print(dna_data.isna().sum())

    # Calculate descriptive statistics and additional distribution measures
    statistics_summary = dna_data.describe().T
    statistics_summary["Skewness"] = dna_data.skew()
    statistics_summary["Kurtosis"] = dna_data.kurtosis()

    print(statistics_summary.to_string())

    # Create a copy of the original dataset for statistical analysis
    dna_data_copy = dna_data.copy()

    return dna_data, dna_data_copy
