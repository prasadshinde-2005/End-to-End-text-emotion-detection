"""Run from your project root with python src/model_building_colab.py."""

import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import f1_score
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "Artifacts_colab"
MODEL_DIR = ROOT / "model_colab"


def main():
    # 1. Read the Colab settings.
    with open(ROOT / "params.yaml", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    model_params = params["model"]
    training = params["training"]
    keras.utils.set_random_seed(training["seed"])

    # 2. Load the vocabulary, label names and training weights.
    with open(ARTIFACTS / "emotion_preprocessing.json", encoding="utf-8") as file:
        settings = json.load(file)

    max_length = settings["max_length"]
    vocab_size = len(settings["vocabulary"])
    num_classes = len(settings["label_names"])

    with open(ARTIFACTS / "class_weights.json", encoding="utf-8") as file:
        weights = json.load(file)

    # JSON converts integer keys to strings. Keras expects integer class IDs.
    class_weights = {int(key): value for key, value in weights.items()}

    # 3. Load the arrays made by Data_preprocessing_colab.py.
    with np.load(ARTIFACTS / "processed_data.npz") as data:
        x_train, y_train = data["x_train"], data["y_train"]
        x_val, y_val = data["x_val"], data["y_val"]
        x_test, y_test = data["x_test"], data["y_test"]

    # 4. Build the same single-layer BiGRU as Emotion_prediction_final.ipynb.
    model = keras.Sequential([
        layers.Input(shape=(max_length,), dtype="int64"),
        layers.Embedding(vocab_size, model_params["embedding_dim"], mask_zero=True),
        layers.SpatialDropout1D(model_params["spatial_dropout"]),
        layers.Bidirectional(layers.GRU(model_params["gru_units"])),
        layers.Dense(model_params["dense_units"], activation="relu"),
        layers.Dropout(model_params["dropout"]),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=training["learning_rate"],
            clipnorm=training["clipnorm"],
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # 5. Keep the weights from the epoch with the lowest validation loss.
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=training["patience"],
        restore_best_weights=True,
    )

    model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        class_weight=class_weights,
        epochs=training["epochs"],
        batch_size=training["batch_size"],
        callbacks=[early_stopping],
    )

    # 6. Save the model. Keep the matching vocabulary in Artifacts_colab.
    MODEL_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / "bigru.keras"
    model.save(model_path)
    print("Saved model:", model_path)

    # 7. Use validation F1 for model selection. Report test results separately.
    val_pred = model.predict(x_val, verbose=0).argmax(axis=1)
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    test_pred = model.predict(x_test, verbose=0).argmax(axis=1)

    metrics = {
        "val_macro_f1": float(f1_score(y_val, val_pred, average="macro")),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "test_macro_f1": float(f1_score(y_test, test_pred, average="macro")),
    }

    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    main()

