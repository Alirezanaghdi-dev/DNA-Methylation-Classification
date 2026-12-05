"""
Exploratory Data Analysis (EDA) and visualization module for DNA methylation features.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from config import PLOTS_DIR


# Plot the distribution of selected features using histograms and KDE
def distribution_value(nrow, ncols, data, cols):
    """
    Plot histograms with KDE for the selected features and save the figure.

    Args:
        nrow (int): Number of subplot rows.
        ncols (int): Number of subplot columns.
        data (pd.DataFrame): DataFrame containing the features.
        cols (list[str]): List of column names to plot.
    """
    fig, axes = plt.subplots(nrow, ncols, figsize=(14, 6))
    axes = axes.flatten()

    for i, col in enumerate(cols):
        sns.histplot(data[col], kde=True, ax=axes[i], bins=20)
        axes[i].set_title(f"Distribution of {col}")
        axes[i].set_xlabel(col)

    # Remove unused subplots
    for j in range(len(cols), len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_distributions.png"))
    plt.show()


# Plot boxplots to identify the distribution and potential outliers
def Wisker(nrow, ncols, data, x):
    """
    Plot boxplots for the specified features and save the figure.

    Args:
        nrow (int): Number of subplot rows.
        ncols (int): Number of subplot columns.
        data (pd.DataFrame): DataFrame containing the features.
        x (list[str]): List of column names to plot.
    """
    fig, axes = plt.subplots(nrow, ncols, figsize=(12, 5))

    if nrow * ncols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, col in enumerate(x):
        sns.boxplot(data=data, x=col, ax=axes[i])
        axes[i].set_title(f"Boxplot of {col}")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_boxplots.png"))
    plt.show()


def plot_methylation_and_correlation(dna_data, dna_data_copy, columns):
    """
    Plot interactive methylation status bar chart and save the feature correlation heatmap.

    Args:
        dna_data (pd.DataFrame): Cleaned numerical DataFrame for correlation analysis.
        dna_data_copy (pd.DataFrame): Copy of original DataFrame for categorical label plotting.
        columns (list[str]): Feature column names to visualize.
    """
    # Convert the target variable from numerical values to categorical labels
    dna_data_copy["methylation_status"] = dna_data_copy["methylation_status"].map(
        {
            0: "Unmethylated",
            1: "Methylated"
        }
    )

    # Plot the distribution of methylation status across the selected features
    fig = px.bar(
        dna_data_copy,
        x="methylation_status",
        y=columns,
        title="Methylation Status by Feature",
        labels={"value": "Value"},
        barmode="group"
    )

    fig.update_layout(
        autosize=False,
        width=1100,
        height=500
    )

    fig.show()

    # Select numerical columns and calculate their correlation matrix
    dna_numeric = dna_data.select_dtypes(include=[np.number])

    corr_matrix = dna_numeric.corr()

    # Plot the correlation heatmap
    plt.figure(figsize=(8, 8))

    heatmap = sns.heatmap(
        corr_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    heatmap.set_title("Correlation Heatmap of DNA Features")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "correlation_heatmap.png"))
    plt.show()
