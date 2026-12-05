"""
Feature selection, neural network training, evaluation, and model saving module.
"""

import os

# Disable oneDNN optimizations in TensorFlow
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import keras

from config import PLOTS_DIR


# Select features using Mutual Information and SelectKBest
def select_features(X_train, y_train, X_test):
    """
    Score and transform features using SelectKBest with mutual_info_classif.

    Args:
        X_train (pd.DataFrame): Training feature matrix.
        y_train (pd.Series): Training target vector.
        X_test (pd.DataFrame): Test feature matrix.

    Returns:
        tuple: (X_train_fs, X_test_fs, fs) transformed splits and fitted selector.
    """
    fs = SelectKBest(score_func=mutual_info_classif, k="all")
    fs.fit(X_train, y_train)

    X_train_fs = fs.transform(X_train)
    X_test_fs = fs.transform(X_test)

    return X_train_fs, X_test_fs, fs


def train_evaluate_and_save(dna_data, model_path):
    """
    Split data, run feature selection, train Keras neural network, evaluate, save plots and model.

    Args:
        dna_data (pd.DataFrame): Cleaned and transformed dataset.
        model_path (str): File path to save the trained Keras model.

    Returns:
        tuple: (model, r) trained Keras model and training History object.
    """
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
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_importance_selectkbest.png"))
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

    # Save trained neural network model
    model.save(model_path)

    # Predict the probability of the positive class
    y_pred_prob = model.predict(X_test_fs)

    # Convert predicted probabilities into binary class predictions
    y_pred = (y_pred_prob > 0.5).astype(int)

    # Calculate the confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Display the confusion matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"))
    plt.show()

    # Print the classification report
    print(classification_report(y_test, y_pred))

    # Plot training and validation loss
    plt.figure()
    plt.plot(r.history["loss"], label="Training Loss")
    plt.plot(r.history["val_loss"], label="Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "training_validation_loss.png"))
    plt.show()

    # Plot training and validation accuracy
    plt.figure()
    plt.plot(r.history["accuracy"], label="Training Accuracy")
    plt.plot(r.history["val_accuracy"], label="Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "training_validation_accuracy.png"))
    plt.show()

    return model, r
