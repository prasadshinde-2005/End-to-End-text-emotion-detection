"""Put this file in src/ and run python src/Data_preprocessing_colab.py."""

import json
import sys
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization

BUCKET = "sp-emotion029"
OUTPUT = Path(__file__).resolve().parents[1] / "Artifacts_colab"
LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
MAX_WORDS = 10000
MAX_LENGTH = 66


def read_csv(s3, split):
    key = f"data/raw/{split}.csv"
    response = s3.get_object(Bucket=BUCKET, Key=key)
    with response["Body"] as file:
        df = pd.read_csv(file, dtype={"text": str, "label": "int64"},
                         keep_default_na=False)
    if not df["label"].isin(range(6)).all():
        raise ValueError(f"Invalid label in {split}. Expected IDs 0 to 5.")
    return df


if __name__ == "__main__":
    # 1. Read the original splits from S3.
    s3 = boto3.client("s3", region_name="ap-southeast-1")
    train = read_csv(s3, "train")
    val = read_csv(s3, "validation")
    test = read_csv(s3, "test")

    # 2. Learn the vocabulary from training text only.
    vectorizer = TextVectorization(
        max_tokens=MAX_WORDS,
        standardize="lower_and_strip_punctuation",
        output_mode="int",
        output_sequence_length=MAX_LENGTH,
    )

    train_text = tf.constant(train["text"].tolist())
    val_text = tf.constant(val["text"].tolist())
    test_text = tf.constant(test["text"].tolist())

    vectorizer.adapt(train_text)

    # 3. Convert each sentence to 66 token IDs.
    x_train = vectorizer(train_text).numpy()
    x_val = vectorizer(val_text).numpy()
    x_test = vectorizer(test_text).numpy()

    y_train = train["label"].to_numpy()
    y_val = val["label"].to_numpy()
    y_test = test["label"].to_numpy()

    # 4. Calculate the same class weights as the final Colab notebook.
    counts = np.bincount(y_train, minlength=6)
    if (counts == 0).any():
        raise ValueError("Training data must contain all six emotions.")

    weights = np.sqrt(counts.max() / counts)
    weights = weights / np.average(weights, weights=counts)
    class_weights = dict(enumerate(weights.tolist()))

    # 5. Save the arrays, weights and vocabulary in a separate folder.
    OUTPUT.mkdir(exist_ok=True)
    np.savez_compressed(
        OUTPUT / "processed_data.npz",
        x_train=x_train, y_train=y_train,
        x_val=x_val, y_val=y_val,
        x_test=x_test, y_test=y_test,
    )

    settings = {
        "vocabulary": vectorizer.get_vocabulary(),
        "max_length": MAX_LENGTH,
        "label_names": LABELS,
    }

    with open(OUTPUT / "emotion_preprocessing.json", "w", encoding="utf-8") as file:
        json.dump(settings, file, indent=2)

    with open(OUTPUT / "class_weights.json", "w", encoding="utf-8") as file:
        json.dump(class_weights, file, indent=2)

    print("Train, validation, test:", x_train.shape, x_val.shape, x_test.shape)
    print("First training text:", train["text"].iloc[0])
    print("First 5 token IDs:", x_train[0, :5])
    print("Class weights:", weights.round(4))
    print("Saved to:", OUTPUT)

    # 6. Optional upload. The existing artifacts/ prefix stays separate.
    if "--upload" in sys.argv:
        for name in ["processed_data.npz", "emotion_preprocessing.json", "class_weights.json"]:
            s3.upload_file(str(OUTPUT / name), BUCKET, f"artifacts_colab/{name}")
            print(f"Uploaded s3://{BUCKET}/artifacts_colab/{name}")

