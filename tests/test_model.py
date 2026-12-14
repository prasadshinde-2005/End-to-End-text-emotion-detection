import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score, f1_score

model = load_model("model_colab/bigru.keras")

data = np.load("Artifacts_colab/processed_data.npz")

x_val = data["x_val"]
y_val = data["y_val"].ravel()

prediction = model.predict(x_val, verbose=0)
y_pred = np.argmax(prediction, axis=1)


def test_model_output():
    assert model.output_shape[-1] == 6


def test_model_accuracy():
    accuracy = accuracy_score(y_val, y_pred)

    assert accuracy >= 0.90, "Accuracy below 90%"


def test_macro_f1():
    score = f1_score(
        y_val,
        y_pred,
        average="macro",
        labels=range(6),
        zero_division=0
    )

    assert score >= 0.85, "Macro F1 below 85%"