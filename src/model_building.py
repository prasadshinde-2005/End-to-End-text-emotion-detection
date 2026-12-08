import json
from pathlib import Path
from shutil import copy2

import numpy as np
import yaml
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    Bidirectional,
    Dense,
    Dropout,
    Embedding,
    GRU,
    Input,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.regularizers import l2

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "Artifacts"
MODEL_DIR = ROOT / "model"


def load_params():
    with (ROOT / "params.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_prepared_data():
    with np.load(ARTIFACTS_DIR / "processed_data.npz") as data:
        return (
            data["x_train"],
            data["y_train"],
            data["x_val"],
            data["y_val"],
            data["x_test"],
            data["y_test"],
        )


def load_json_artifact(filename):
    path = ARTIFACTS_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


def build_bigru_model(preprocessing, model_params):
    model = Sequential([
        Input(shape=(preprocessing["max_length"],), dtype="int32"),
        Embedding(
            input_dim=preprocessing["max_words"],
            output_dim=model_params["embedding_dim"],
            mask_zero=True,
        ),
        Bidirectional(
            GRU(model_params["gru_units_1"], return_sequences=True)
        ),
        Dropout(model_params["dropout"]),
        Bidirectional(GRU(model_params["gru_units_2"])),
        Dropout(model_params["dropout"]),
        Dense(
            model_params["dense_units"],
            activation="relu",
            kernel_regularizer=l2(model_params["l2"]),
        ),
        Dropout(model_params["dropout"]),
        Dense(preprocessing["num_classes"], activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    params = load_params()
    training_params = params["training"]
    preprocessing = load_json_artifact("preprocessing_config.json")

    saved_weights = load_json_artifact("class_weights.json")
    # JSON stores dictionary keys as strings. Keras uses integer class IDs.
    class_weights = {
        int(label): weight for label, weight in saved_weights.items()
    }

    x_train, y_train, x_val, y_val, x_test, y_test = load_prepared_data()

    model = build_bigru_model(preprocessing, params["model"])

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=training_params["patience"],
        restore_best_weights=True,
    )

    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=training_params["epochs"],
        batch_size=training_params["batch_size"],
        class_weight=class_weights,
        callbacks=[early_stopping],
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "bigru.keras"
    model.save(model_path)

    for filename in ("tokenizer.json", "preprocessing_config.json"):
        copy2(ARTIFACTS_DIR / filename, MODEL_DIR / filename)

    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
    }
    (ROOT / "metrics.json").write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8",
    )

    print(f"Test accuracy: {test_accuracy:.2%}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()