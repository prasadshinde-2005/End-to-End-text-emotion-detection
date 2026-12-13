import mlflow
import dagshub
import numpy as np
import matplotlib.pyplot as plt
import yaml
from model_registry import register_new_model
from tensorflow.keras.models import load_model
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    ConfusionMatrixDisplay
)

# Load parameters
with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

# Load trained model
model = load_model("model/bigru.keras")

# Load test data
with np.load("Artifacts/processed_data.npz") as data:
    X_test = data["x_test"]
    y_test = data["y_test"]

# Emotion classes
class_ids = [0, 1, 2, 3, 4, 5]

label_names = [
    "sadness", "joy", "love",
    "anger", "fear", "surprise"
]

# Connect MLflow with DagsHub
dagshub.init(
    repo_owner="prasadshinde-2005",
    repo_name="End-to-End-text-emotion-detection",
    mlflow=True
)

# Create experiment
mlflow.set_experiment("Emotion_Classification")

# Start MLflow run
with mlflow.start_run(run_name="BiGRU"):

    # Log model parameters
    mlflow.log_param("model", "BiGRU")
    mlflow.log_params(params["model"])
    mlflow.log_params(params["training"])

    print(mlflow.get_tracking_uri())
    print("Successfully connected to DagsHub")

    # Model evaluation
    test_loss, test_accuracy = model.evaluate(
        X_test, y_test, verbose=0
    )

    # Model prediction
    probabilities = model.predict(X_test, verbose=0)
    predictions = probabilities.argmax(axis=1)

    # Calculate macro F1 score
    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=class_ids,
        average="macro",
        zero_division=0
    )

    # Calculate weighted F1 score
    weighted_f1 = f1_score(
        y_test,
        predictions,
        labels=class_ids,
        average="weighted",
        zero_division=0
    )

    # Calculate precision
    precision = precision_score(
        y_test,
        predictions,
        labels=class_ids,
        average="macro",
        zero_division=0
    )

    # Calculate recall
    recall = recall_score(
        y_test,
        predictions,
        labels=class_ids,
        average="macro",
        zero_division=0
    )

    # Log evaluation metrics
    mlflow.log_metrics({
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "macro_precision": float(precision),
        "macro_recall": float(recall)
    })

    # Classification report
    report = classification_report(
        y_test,
        predictions,
        labels=class_ids,
        target_names=label_names,
        zero_division=0
    )

    print(report)

    # Log classification report
    mlflow.log_text(
        report,
        "classification_report.txt"
    )

    # Create confusion matrix
    fig, ax = plt.subplots(figsize=(8, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=class_ids,
        display_labels=label_names,
        normalize="true",
        values_format=".2f",
        cmap="Blues",
        ax=ax
    )

    plt.title("BiGRU Confusion Matrix")
    plt.tight_layout()

    # Log confusion matrix
    mlflow.log_figure(
        fig,
        "confusion_matrix.png"
    )

    plt.close(fig)

    # Log trained model and preprocessing artifacts
    mlflow.log_artifacts(
        "model",
        artifact_path="model"
    )

    # Log parameter configuration
    mlflow.log_artifact("params.yaml")

    # For model registry
    register_new_model(model , macro_f1)

    # Print evaluation results
    print(f"Test accuracy: {test_accuracy:.3f}")
    print(f"Test loss: {test_loss:.3f}")
    print(f"Macro F1: {macro_f1:.3f}")
    print(f"Weighted F1: {weighted_f1:.3f}")
    print(f"Macro precision: {precision:.3f}")
    print(f"Macro recall: {recall:.3f}")

    print("MLflow tracking completed successfully.")