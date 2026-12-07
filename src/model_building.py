import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.utils.class_weight import compute_class_weight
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


def load_params():
    with open(ROOT / "params.yaml", "r") as file:
        return yaml.safe_load(file)


def load_prepared_data():
    data = np.load(ROOT / "artifacts" / "prepared_data.npz")

    return (
        data["x_train"],
        data["y_train"],
        data["x_val"],
        data["y_val"],
        data["x_test"],
        data["y_test"],
    )


def create_class_weights(y_train):
    classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )
    return dict(zip(classes, weights))


def build_bigru_model(max_words, max_length, num_classes, model_params):
    model = Sequential([
        Input(shape=(max_length,)),
        Embedding(
            input_dim=max_words,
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
        Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate():
    params = load_params()
    x_train, y_train, x_val, y_val, x_test, y_test = load_prepared_data()

    num_classes = len(np.unique(y_train))
    class_weights = create_class_weights(y_train)

    model = build_bigru_model(
        max_words=params["data"]["max_words"],
        max_length=params["data"]["max_length"],
        num_classes=num_classes,
        model_params=params["model"],
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=params["training"]["patience"],
        restore_best_weights=True,
    )

    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=params["training"]["epochs"],
        batch_size=params["training"]["batch_size"],
        class_weight=class_weights,
        callbacks=[early_stopping],
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

    artifacts_dir = ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model.save(artifacts_dir / "bigru.keras")

    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
    }

    with open(ROOT / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)


def main():
    train_and_evaluate()


if __name__ == "__main__":
    main()