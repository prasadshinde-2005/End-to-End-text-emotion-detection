import mlflow
import mlflow.keras

MODEL_NAME = "EmotionDetection"

def register_new_model(model, score):

    client = mlflow.MlflowClient()

    # Log model
    info = mlflow.keras.log_model(
        model,
        name="bigru"
    )

    # Register model
    new_model = mlflow.register_model(
        info.model_uri,
        MODEL_NAME
    )

    # Check existing champion
    aliases = client.get_registered_model(MODEL_NAME).aliases

    if "champion" in aliases:

        champion = client.get_model_version_by_alias(
            MODEL_NAME, "champion"
        )

        old_run = client.get_run(champion.run_id)
        old_score = old_run.data.metrics["val_macro_f1"]

        if score <= old_score:
            print("Existing champion is better or equal")
            return

    # Promote new model
    client.set_registered_model_alias(
        MODEL_NAME,
        "champion",
        new_model.version
    )

    print("New model promoted to Champion")