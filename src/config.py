"""
Configuration module for the DNA Methylation Classification project.

Defines file paths (aligned with the project directory structure) and
the list of numerical feature columns used across the pipeline.
"""

DATA_PATH = "../data/full_dataset.csv"
PLOTS_DIR = "../artifact/plots"
MODELS_DIR = "../artifact/models"
MODEL_PATH = "../artifact/models/dna_methylation_model.keras"

# Define the numerical features used for analysis
COLUMNS = [
    "cpg_density",
    "genomic_location",
    "regulatory_score",
    "conservation_score"
]
