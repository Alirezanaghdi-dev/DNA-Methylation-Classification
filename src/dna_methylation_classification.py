import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from scipy.stats import shapiro
import plotly.express as px
import seaborn as sns
from sklearn.metrics import classification_report

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import os

# Disable oneDNN optimizations in TensorFlow
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import keras

sns.set()


# Plot the distribution of selected features using histograms and KDE
def distribution_value(nrow, ncols, data, cols):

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
    plt.show()


# Plot boxplots to identify the distribution and potential outliers
def Wisker(nrow, ncols, data, x):
    fig, axes = plt.subplots(nrow, ncols, figsize=(12, 5))

    if nrow * ncols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, col in enumerate(x):
        sns.boxplot(data=data, x=col, ax=axes[i])
        axes[i].set_title(f"Boxplot of {col}")

    plt.tight_layout()
    plt.show()


# Identify and remove outliers using the IQR method
def identifiy_and_remove_outlier(df):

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


# Perform the Shapiro-Wilk test to check whether features follow a normal distribution
def shapiro_test(df, columns):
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


# Select features using Mutual Information and SelectKBest
def select_features(X_train, y_train, X_test):

    fs = SelectKBest(score_func=mutual_info_classif, k="all")
    fs.fit(X_train, y_train)

    X_train_fs = fs.transform(X_train)
    X_test_fs = fs.transform(X_test)

    return X_train_fs, X_test_fs, fs


# Load the DNA methylation dataset
dna_data = pd.read_csv("../data/full_dataset.csv")

# Define the numerical features used for analysis
columns = [
    "cpg_density",
    "genomic_location",
    "regulatory_score",
    "conservation_score"
]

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


# Plot feature distributions after transformation
distribution_value(
    2,
    2,
    dna_data,
    [
        "cpg_density",
        "genomic_location",
        "regulatory_score",
        "conservation_score"
    ]
)


# Remove outliers using the IQR method
dna_data = identifiy_and_remove_outlier(dna_data)


# Visualize feature distributions using boxplots
Wisker(2, 2, dna_data, columns)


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

plt.show()


# Separate input features (X) and target variable (y)
X = dna_data.drop("methylation_status", axis=1)
y = dna_data["methylation_status"]


# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.35,
    random_state=42
)


# Perform feature selection using Mutual Information
X_train_fs, X_test_fs, fs = select_features(
    X_train,
    y_train,
    X_test
)


# Create a DataFrame containing each feature and its Mutual Information score
feature_scores = pd.DataFrame(
    {
        "feature": X_train.columns,
        "score": fs.scores_
    }
)

feature_score = feature_scores.sort_values(
    by="score",
    ascending=True
)

print(feature_score)


# Plot feature scores obtained from SelectKBest
plt.figure(figsize=(12, 8))

plt.barh(
    feature_scores["feature"],
    feature_scores["score"]
)

plt.xlabel("Feature Score")
plt.ylabel("Features")
plt.title("Feature Importance (SelectKBest)")

plt.show()


# Get the number of selected features
D = X_train_fs.shape[1]

print(D)


# Build a binary classification neural network
model = keras.models.Sequential([
    keras.layers.Input(shape=(D,)),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid")
])


# Compile the neural network using binary cross-entropy loss
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# Train the neural network and validate it using the test set
r = model.fit(
    X_train_fs,
    y_train,
    validation_data=(X_test_fs, y_test),
    epochs=100
)


# Display the training history object
print(r)


# Predict the probability of the positive class
y_pred_prob = model.predict(X_test_fs)


# Convert predicted probabilities into binary class predictions
y_pred = (y_pred_prob > 0.5).astype(int)


# Calculate the confusion matrix
cm = confusion_matrix(y_test, y_pred)


# Display the confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()

plt.show()


# Print the classification report
print(classification_report(y_test, y_pred))


# Plot training and validation loss
plt.plot(r.history["loss"], label="Training Loss")
plt.plot(r.history["val_loss"], label="Validation Loss")

plt.show()


# Plot training and validation accuracy
plt.plot(r.history["accuracy"], label="Training Accuracy")
plt.plot(r.history["val_accuracy"], label="Validation Accuracy")

plt.show()