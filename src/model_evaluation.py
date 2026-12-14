"""Run python src/model_evaluation_colab.py to evaluate locally.
Add --log for DagsHub, or --register for logging and champion selection.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, f1_score
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "Artifacts_colab"
SETTINGS = ARTIFACTS / "emotion_preprocessing.json"
MODEL_PATH = ROOT / "model_colab" / "bigru.keras"
PARAMS = ROOT / "params.yaml"
REPORTS = ROOT / "reports_colab"
MODEL_NAME = "EmotionDetectionColab"


def evaluate():
    # 1. Load the trained BiGRU and the matching Colab data.
    model = load_model(MODEL_PATH)
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    names = settings["label_names"]
    ids = list(range(len(names)))

    with np.load(ARTIFACTS / "processed_data.npz") as data:
        x_val, y_val = data["x_val"], data["y_val"]
        x_test, y_test = data["x_test"], data["y_test"]

    if model.layers[0].input_dim != len(settings["vocabulary"]):
        raise ValueError("The model and saved vocabulary have different sizes.")
    if model.output_shape[-1] != len(names):
        raise ValueError("The number of model outputs and emotion labels differs.")

    # 2. Use validation Macro F1 for champion selection.
    val_pred = model.predict(x_val, verbose=0).argmax(axis=1)
    val_macro_f1 = f1_score(y_val, val_pred, labels=ids, average="macro", zero_division=0)

    # 3. Report performance on the separate test set.
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    test_pred = model.predict(x_test, verbose=0).argmax(axis=1)
    options = dict(labels=ids, target_names=names, zero_division=0)
    report = classification_report(y_test, test_pred, digits=3, **options)
    scores = classification_report(y_test, test_pred, output_dict=True, **options)

    metrics = {
        "val_macro_f1": float(val_macro_f1),
        "test_loss": float(loss),
        "test_accuracy": float(accuracy),
        "test_macro_f1": float(scores["macro avg"]["f1-score"]),
        "test_weighted_f1": float(scores["weighted avg"]["f1-score"]),
        "test_macro_precision": float(scores["macro avg"]["precision"]),
        "test_macro_recall": float(scores["macro avg"]["recall"]),
    }
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError("Invalid metric detected. Check the saved model and data.")

    # 4. Save results before making any network requests.
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=4), encoding="utf-8")
    (REPORTS / "classification_report.txt").write_text(report, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_test, test_pred, labels=ids, display_labels=names,
        normalize="true", values_format=".2f", cmap="Blues", ax=ax,
    )
    ax.set_title("BiGRU test predictions by true emotion")
    fig.tight_layout()
    fig.savefig(REPORTS / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(report)
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print("Local reports:", REPORTS)
    return model, metrics, x_val[:1]


def log_run(model, metrics, example, register):
    # 5. Only online modes need DagsHub and MLflow 3.
    import dagshub
    import mlflow
    import mlflow.keras

    params = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))
    dagshub.init(
        repo_owner="prasadshinde-2005",
        repo_name="End-to-End-text-emotion-detection",
        mlflow=True,
    )
    mlflow.set_experiment("Emotion_Classification")

    with mlflow.start_run(run_name="BiGRU_Colab"):
        mlflow.log_param("model", "BiGRU_Colab")
        mlflow.log_params(params["model"])
        mlflow.log_params(params["training"])
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(PARAMS))
        mlflow.log_artifact(str(SETTINGS), artifact_path="preprocessing")
        for name in ("metrics.json", "classification_report.txt", "confusion_matrix.png"):
            mlflow.log_artifact(str(REPORTS / name), artifact_path="reports")

        info = mlflow.keras.log_model(model, name="bigru", input_example=example)
        print("Logged model and reports to MLflow.")
        if not register:
            return

        # 6. Register once and keep the champion if the new score is tied or lower.
        candidate = mlflow.register_model(info.model_uri, MODEL_NAME)
        print(f"Registered {MODEL_NAME} version {candidate.version}")
        client = mlflow.MlflowClient()
        aliases = client.get_registered_model(MODEL_NAME).aliases
        if "champion" in aliases:
            old = client.get_model_version_by_alias(MODEL_NAME, "champion")
            old_f1 = client.get_run(old.run_id).data.metrics.get("val_macro_f1")
            if old_f1 is None or not np.isfinite(old_f1):
                raise ValueError("Champion has no valid val_macro_f1. Alias left unchanged.")
            if metrics["val_macro_f1"] <= old_f1:
                print(f"Keeping champion v{old.version}, validation Macro F1 = {old_f1:.4f}")
                return

        client.set_registered_model_alias(MODEL_NAME, "champion", candidate.version)
        print(f"New champion: {MODEL_NAME} v{candidate.version}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--log", action="store_true", help="Log to DagsHub without registering")
    mode.add_argument("--register", action="store_true", help="Log, register and compare with champion")
    args = parser.parse_args()

    model, metrics, example = evaluate()
    if args.log or args.register:
        log_run(model, metrics, example, args.register)
