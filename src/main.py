"""
Main entry point for running the DNA Methylation Classification pipeline.
"""

import seaborn as sns

from config import DATA_PATH, COLUMNS, MODEL_PATH
from data_loader import load_and_inspect_data
from preprocessing import apply_normality_transformation, identifiy_and_remove_outlier
from eda import distribution_value, Wisker, plot_methylation_and_correlation
from modeling import train_evaluate_and_save


def main():
    """
    Execute the full pipeline: loading, preprocessing, EDA, feature selection, training, and saving.
    """
    sns.set()

    dna_data, dna_data_copy = load_and_inspect_data(DATA_PATH)

    dna_data = apply_normality_transformation(dna_data, dna_data_copy, COLUMNS)

    # Plot feature distributions after transformation
    distribution_value(2, 2, dna_data, COLUMNS)

    # Remove outliers using the IQR method
    dna_data = identifiy_and_remove_outlier(dna_data)

    # Visualize feature distributions using boxplots
    Wisker(2, 2, dna_data, COLUMNS)

    plot_methylation_and_correlation(dna_data, dna_data_copy, COLUMNS)

    train_evaluate_and_save(dna_data, MODEL_PATH)


if __name__ == "__main__":
    main()
