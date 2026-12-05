# DNA Methylation Classification Using Neural Network

This project focuses on analyzing DNA methylation data and predicting the methylation status of DNA samples using a Neural Network-based binary classification model.

The project includes exploratory data analysis (EDA), statistical analysis, normality testing, outlier detection, feature transformation, correlation analysis, feature selection using Mutual Information, and binary classification using a Neural Network.

---

## Project Overview

DNA methylation is an important epigenetic mechanism that can regulate gene expression and influence various biological processes.

In this project, several numerical features related to DNA methylation are analyzed:

* `cpg_density`
* `genomic_location`
* `regulatory_score`
* `conservation_score`

The target variable is:

* `methylation_status`

The target contains two classes:

* `0` → Unmethylated
* `1` → Methylated

The main objective is to use the available DNA-related features to classify samples into **Methylated** and **Unmethylated** categories.

---

## Dataset

The dataset contains **1000 samples** and **5 columns**.

### Features

| Feature              | Description                                                                       |
| -------------------- | --------------------------------------------------------------------------------- |
| `cpg_density`        | Represents the density of CpG sites in the genomic region                         |
| `genomic_location`   | Represents the genomic location associated with the sample                        |
| `regulatory_score`   | Represents the regulatory potential or regulatory relevance of the genomic region |
| `conservation_score` | Represents the evolutionary conservation level of the genomic region              |

### Target

| Target                   | Description  |
| ------------------------ | ------------ |
| `methylation_status = 0` | Unmethylated |
| `methylation_status = 1` | Methylated   |

---

## Technologies and Libraries

The project was implemented using Python and the following libraries:

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Plotly
* SciPy
* Scikit-learn
* Keras

### Main Libraries Used

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from scipy.stats import shapiro

from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import mutual_info_classif

from sklearn.model_selection import train_test_split

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

import keras
```

---

## Project Workflow

The overall workflow of the project is:

```text
Load Dataset
      │
      ▼
Initial Data Inspection
      │
      ▼
Descriptive Statistics
      │
      ▼
Missing Value Analysis
      │
      ▼
Shapiro-Wilk Normality Test
      │
      ▼
Feature Transformation
      │
      ▼
Outlier Detection and Removal
      │
      ▼
Data Visualization
      │
      ▼
Correlation Analysis
      │
      ▼
Train/Test Split
      │
      ▼
Feature Selection
      │
      ▼
Neural Network
      │
      ▼
Model Evaluation
```

---

## 1. Data Loading and Initial Inspection

The dataset is loaded using Pandas:

```python
dna_data = pd.read_csv("../data/full_dataset.csv")
```

The following checks are performed:

* Displaying the first rows of the dataset
* Checking dataset information
* Checking missing values

```python
print(dna_data.head().to_string())
print(dna_data.info())
print(dna_data.isna().sum())
```

---

## 2. Exploratory Data Analysis

Descriptive statistics are calculated using:

```python
dna_data.describe().T
```

Additional statistical measures are also calculated:

* Skewness
* Kurtosis

```python
statistics_summary["Skewness"] = dna_data.skew()
statistics_summary["Kurtosis"] = dna_data.kurtosis()
```

These statistics provide information about the distribution and shape of the numerical features.

---

## 3. Normality Testing

The **Shapiro-Wilk test** is used to evaluate whether the numerical features follow a normal distribution.

The test returns:

* Test statistic
* P-value
* Normality result

The decision rule is based on a significance level of `0.05`:

```text
p-value > 0.05
→ Fail to reject H0
→ Data is considered normally distributed

p-value < 0.05
→ Reject H0
→ Data is considered not normally distributed
```

For features that did not satisfy the normality test, a transformation was applied using:

```python
np.log1p(1 - dna_data[col])
```

---

## 4. Data Distribution Visualization

The distribution of the numerical features is visualized using histograms and KDE curves.

The following features are visualized:

* `cpg_density`
* `genomic_location`
* `regulatory_score`
* `conservation_score`

The visualization is implemented using Seaborn:

```python
sns.histplot(
    data[col],
    kde=True,
    bins=20
)
```

This allows the distribution and potential skewness of the features to be visually inspected.

---

## 5. Outlier Detection

Outliers are detected using the **Interquartile Range (IQR)** method.

The IQR is calculated as:

```text
IQR = Q3 - Q1
```

The lower and upper boundaries are:

```text
Lower Bound = Q1 - 1.5 × IQR

Upper Bound = Q3 + 1.5 × IQR
```

Values outside these boundaries are considered outliers.

### Outlier Detection Results

The original dataset contained:

```text
1000 rows × 5 columns
```

After outlier removal:

```text
994 rows × 5 columns
```

A total of **6 outliers** were detected.

| Feature              | Number of Outliers |
| -------------------- | -----------------: |
| `cpg_density`        |                  4 |
| `genomic_location`   |                  0 |
| `regulatory_score`   |                  0 |
| `conservation_score` |                  2 |
| `methylation_status` |                  0 |
| **Total**            |              **6** |

The largest number of detected outliers was found in `cpg_density`.

---

## 6. Boxplot Visualization

Boxplots are used to visualize the feature distributions and identify potential outliers.

The boxplots are generated for:

* `cpg_density`
* `genomic_location`
* `regulatory_score`
* `conservation_score`

This visualization is performed after the outlier removal process.

---

## 7. Methylation Status Visualization

The numerical target variable is converted into categorical labels:

```python
0 → Unmethylated
1 → Methylated
```

Plotly is used to visualize the methylation status across the selected features.

---

## 8. Correlation Analysis

A correlation matrix is calculated for the numerical variables:

```python
corr_matrix = dna_numeric.corr()
```

A heatmap is then generated using Seaborn.

The correlation heatmap helps analyze the relationships between numerical features and identify potential correlations between variables.

---

## 9. Train/Test Split

The dataset is divided into training and testing sets using:

```python
train_test_split(
    X,
    y,
    test_size=0.35,
    random_state=42
)
```

The configuration is:

* **Training set:** 65%
* **Testing set:** 35%
* **Random State:** 42

The test set contains **348 samples**.

---

## 10. Feature Selection

Feature selection is performed using:

* `SelectKBest`
* `mutual_info_classif`

The implementation uses:

```python
SelectKBest(
    score_func=mutual_info_classif,
    k="all"
)
```

Mutual Information measures the dependency between each feature and the target variable.

### Feature Scores

The resulting scores are:

| Feature              | Mutual Information Score |
| -------------------- | -----------------------: |
| `conservation_score` |                 0.023528 |
| `genomic_location`   |                 0.050412 |
| `cpg_density`        |                 0.080458 |
| `regulatory_score`   |                 0.181897 |

### Feature Ranking

Based on the Mutual Information scores:

1. `regulatory_score` — **0.181897**
2. `cpg_density` — **0.080458**
3. `genomic_location` — **0.050412**
4. `conservation_score` — **0.023528**

The highest Mutual Information score belongs to `regulatory_score`, indicating that it has the strongest measured dependency with the target among the analyzed features.

---

## 11. Neural Network Architecture

A simple feed-forward Neural Network is used for binary classification.

The model architecture consists of:

```text
Input Layer
     │
     ▼
Dense Layer
64 Neurons
ReLU Activation
     │
     ▼
Output Layer
1 Neuron
Sigmoid Activation
```

The model is defined as:

```python
model = keras.models.Sequential([
    keras.layers.Input(shape=(D,)),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid")
])
```

### Model Configuration

| Parameter         | Value                |
| ----------------- | -------------------- |
| Input Features    | 4                    |
| Hidden Layer      | Dense                |
| Hidden Neurons    | 64                   |
| Hidden Activation | ReLU                 |
| Output Neurons    | 1                    |
| Output Activation | Sigmoid              |
| Optimizer         | Adam                 |
| Loss Function     | Binary Cross-Entropy |
| Metric            | Accuracy             |
| Epochs            | 100                  |

---

## 12. Model Training

The Neural Network is trained for 100 epochs.

```python
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
```

The model is trained using the training data and evaluated on the test data during training.

The training process showed a significant improvement in performance over the epochs.

At the beginning of training:

```text
Training Accuracy ≈ 0.59
Validation Accuracy ≈ 0.51
```

At the end of training:

```text
Training Accuracy ≈ 0.97
Validation Accuracy ≈ 0.97
```

The final training results at epoch 100 were:

```text
Training Accuracy: 0.9706
Training Loss:     0.1395

Validation Accuracy: 0.9684
Validation Loss:     0.1553
```

The validation accuracy reached its highest reported value of approximately **0.9684** at epoch 100.

---

## 13. Model Evaluation

The trained model predicts the probability of the positive class:

```python
y_pred_prob = model.predict(X_test_fs)
```

The probabilities are converted into binary predictions using a threshold of `0.5`:

```python
y_pred = (y_pred_prob > 0.5).astype(int)
```

The model is evaluated using:

* Confusion Matrix
* Classification Report
* Precision
* Recall
* F1-Score
* Accuracy

---

## 14. Classification Report

The final classification report on the test set is:

| Class            | Precision |   Recall | F1-Score | Support |
| ---------------- | --------: | -------: | -------: | ------: |
| 0                |      0.97 |     0.97 |     0.97 |     172 |
| 1                |      0.97 |     0.97 |     0.97 |     176 |
| **Accuracy**     |           |          | **0.97** | **348** |
| **Macro Avg**    |  **0.97** | **0.97** | **0.97** | **348** |
| **Weighted Avg** |  **0.97** | **0.97** | **0.97** | **348** |

The model achieved an overall accuracy of approximately **97%** on the test set.

Both classes achieved balanced performance:

* Class 0 F1-score: **0.97**
* Class 1 F1-score: **0.97**

This indicates that the model performed similarly well for both methylation classes.

---

## 15. Training Curves

The project also visualizes the following training metrics:

### Loss

The training and validation loss curves are plotted to monitor model convergence and potential overfitting.

```python
plt.plot(r.history["loss"], label="Training Loss")
plt.plot(r.history["val_loss"], label="Validation Loss")
```

### Accuracy

Training and validation accuracy are also visualized:

```python
plt.plot(r.history["accuracy"], label="Training Accuracy")
plt.plot(r.history["val_accuracy"], label="Validation Accuracy")
```

These plots provide a visual representation of the model's learning process throughout the 100 training epochs.

---

## Results Summary

The final results of the project can be summarized as follows:

| Metric                             |             Result |
| ---------------------------------- | -----------------: |
| Initial Dataset Size               |       1000 samples |
| Number of Features                 |                  4 |
| Outliers Detected                  |                  6 |
| Final Dataset Size                 |        994 samples |
| Test Set Size                      |        348 samples |
| Number of Training Epochs          |                100 |
| Final Training Accuracy            |             97.06% |
| Final Validation Accuracy          |             96.84% |
| Test Accuracy                      |                97% |
| Class 0 F1-Score                   |               0.97 |
| Class 1 F1-Score                   |               0.97 |
| Best Feature by Mutual Information | `regulatory_score` |
| Best Mutual Information Score      |           0.181897 |

---

## Key Findings

* The dataset initially contained **1000 samples** and **5 columns**.
* A total of **6 outliers** were detected using the IQR method.
* After removing outliers, the dataset contained **994 samples**.
* `regulatory_score` achieved the highest Mutual Information score among the analyzed features.
* The Neural Network successfully learned to classify the two methylation classes.
* The final model achieved approximately **97% classification accuracy** on the test set.
* Precision, recall, and F1-score were balanced between the two classes.
* The final validation accuracy reached approximately **96.84%**.

---

## Project Structure

```text
DNA-Methylation-Classification/
├── data/
│   └── full_dataset.csv
├── src/
│   ├── config.py          # File paths and feature column constants
│   ├── data_loader.py     # Data loading and descriptive statistics
│   ├── eda.py   # Shapiro-Wilk normality test, log1p transform, IQR outlier removal
│   ├── main.py             # Feature distributions, boxplots, methylation bar chart, correlation heatmap
│   ├── modeling.py        # SelectKBest feature selection, Keras neural network, evaluation, model saving
│   └── preprocessing.py            # Main entry point to run the full pipeline
├── artifact/
│   ├── plots/             # Generated EDA, feature importance, confusion matrix, and training curves
│   └── models/
│       └── dna_methylation_model.keras
├── .gitignore
└── README.md
```

---

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/DNA-Methylation-Classification.git
```

### 2. Navigate to the Project Directory

```bash
cd DNA-Methylation-Classification
```

### 3. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn plotly scipy scikit-learn tensorflow keras
```

### 4. Run the Pipeline

Navigate to the `src/` directory and run `main.py`:

```bash
cd src
python main.py
```

Make sure the dataset is available at:

```text
data/full_dataset.csv
```

---

## Conclusion

This project demonstrates a complete machine learning workflow for DNA methylation classification.

The workflow combines exploratory data analysis, statistical testing, data transformation, outlier detection, correlation analysis, feature selection, and Neural Network classification.

The final Neural Network model achieved approximately **97% accuracy** on the test dataset, with balanced precision, recall, and F1-scores for both methylation classes.

Among the analyzed features, `regulatory_score` achieved the highest Mutual Information score, suggesting that it had the strongest measured relationship with the methylation status target in this dataset.

Overall, the project demonstrates how statistical analysis and machine learning techniques can be combined to investigate DNA-related data and build a binary classification model.
