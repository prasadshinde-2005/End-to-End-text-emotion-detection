import mlflow
import mlflow.keras
import dagshub
import numpy as np

from tensorflow.keras.models import load_model
from sklearn.metrics import f1_score


# Connect DagsHub
dagshub.init(
    repo_owner="prasadshinde-2005",
    repo_name="End-to-End-text-emotion-detection",
    mlflow=True
)

mlflow.set_experiment("Emotion_Classification")

client = mlflow.MlflowClient()

MODEL_NAME = "EmotionDetectionColab"


# Load trained model
model = load_model("model_colab/bigru.keras", compile=False)


# Load validation data
data = np.load("Artifacts_colab/processed_data.npz")

x_val = data["x_val"]
y_val = data["y_val"]


# Calculate validation Macro F1
prediction = model.predict(x_val, verbose=0)

y_pred = prediction.argmax(axis=1)

new_score = f1_score(y_val, y_pred, average="macro")

print("New model score:", new_score)


# Register new model
with mlflow.start_run(run_name="Model_Registry"):

    mlflow.log_metric("val_macro_f1", new_score)

    mlflow.log_artifact(
        "Artifacts_colab/emotion_preprocessing.json",
        artifact_path="preprocessing"
    )

    model_info = mlflow.keras.log_model(
        model,
        name="bigru",
    )

    new_model = mlflow.register_model(
        model_info.model_uri,
        MODEL_NAME
    )

    print("Registered model version:", new_model.version)

# Check existing champion
aliases = client.get_registered_model(MODEL_NAME).aliases

old_score = -1

if "champion" in aliases:

    champion = client.get_model_version_by_alias(
        MODEL_NAME, "champion"
    )

    old_run = client.get_run(champion.run_id)

    old_score = old_run.data.metrics["val_macro_f1"]

    print("Old model score:", old_score)


# Compare both models
if new_score > old_score:

    client.set_registered_model_alias(
        MODEL_NAME,
        "champion",
        new_model.version
    )

    print("New Champion Selected")

else:
    print("Keeping Existing Champion")