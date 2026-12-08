import json
from contextlib import closing
from io import BytesIO
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

BUCKET_NAME = "sp-emotion029"
AWS_REGION = "ap-southeast-1"
RAW_PREFIX = "data/raw"  # Use "data/raw" if that is the path inside your S3 bucket.

MAX_WORDS = 10_000
MAX_LENGTH = 66
PADDING = "post"
TRUNCATING = "post"

# Creates artifacts/ in the project root when this file is inside src/.
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "Artifacts"


def read_s3_csv(s3, bucket_name, split):
    key = f"{RAW_PREFIX}/{split}.csv"
    response = s3.get_object(Bucket=bucket_name, Key=key)

    with closing(response["Body"]) as body:
        return pd.read_csv(
            BytesIO(body.read()),
            dtype={"text": str, "label": "int64"},
            keep_default_na=False,
        )


def prepare_sequences(
    df_train, df_test, df_val, max_words=MAX_WORDS, max_length=MAX_LENGTH
):
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(df_train["text"])

    padded_splits = []
    for df in (df_train, df_test, df_val):
        sequences = tokenizer.texts_to_sequences(df["text"])
        padded = pad_sequences(
            sequences,
            maxlen=max_length,
            padding=PADDING,
            truncating=TRUNCATING,
        )
        padded_splits.append(padded)

    x_train, x_test, x_val = padded_splits
    return tokenizer, x_train, x_test, x_val


def prepare_labels(train_label, test_label, val_label):
    y_train = np.asarray(train_label, dtype=np.int64)
    y_test = np.asarray(test_label, dtype=np.int64)
    y_val = np.asarray(val_label, dtype=np.int64)
    return y_train, y_test, y_val, len(np.unique(y_train))


def calculate_class_weights(train_labels):
    classes = np.unique(train_labels)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_labels,
    )
    return {int(label): float(weight) for label, weight in zip(classes, weights)}


def create_early_stopping():
    return EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )


def main(df_train, df_test, df_val, train_label, test_label, val_label):
    tokenizer, x_train, x_test, x_val = prepare_sequences(
        df_train, df_test, df_val
    )
    y_train, y_test, y_val, num_classes = prepare_labels(
        train_label, test_label, val_label
    )

    return {
        "tokenizer": tokenizer,
        "class_weights": calculate_class_weights(y_train),
        "num_classes": num_classes,
        "x_train": x_train,
        "x_test": x_test,
        "x_val": x_val,
        "y_train": y_train,
        "y_test": y_test,
        "y_val": y_val,
        "early_stopping": create_early_stopping(),
    }


def preprocess_from_s3(bucket_name=BUCKET_NAME, region=AWS_REGION):
    s3 = boto3.client("s3", region_name=region)

    df_train = read_s3_csv(s3, bucket_name, "train")
    df_test = read_s3_csv(s3, bucket_name, "test")
    df_val = read_s3_csv(s3, bucket_name, "validation")

    return main(
        df_train, df_test, df_val,
        df_train["label"], df_test["label"], df_val["label"],
    )


def save_artifacts(data, bucket_name=BUCKET_NAME, region=AWS_REGION):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer_path = ARTIFACTS_DIR / "tokenizer.json"
    tokenizer_path.write_text(data["tokenizer"].to_json(), encoding="utf-8")

    weights_path = ARTIFACTS_DIR / "class_weights.json"
    weights_path.write_text(
        json.dumps(data["class_weights"], indent=2),
        encoding="utf-8",
    )

    config = {
        "max_words": MAX_WORDS,
        "max_length": MAX_LENGTH,
        "padding": PADDING,
        "truncating": TRUNCATING,
        "num_classes": data["num_classes"],
    }
    config_path = ARTIFACTS_DIR / "preprocessing_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    arrays_path = ARTIFACTS_DIR / "processed_data.npz"
    np.savez_compressed(
        arrays_path,
        x_train=data["x_train"],
        y_train=data["y_train"],
        x_val=data["x_val"],
        y_val=data["y_val"],
        x_test=data["x_test"],
        y_test=data["y_test"],
    )

    s3 = boto3.client("s3", region_name=region)
    for path in (tokenizer_path, weights_path, config_path, arrays_path):
        key = f"artifacts/{path.name}"
        s3.upload_file(str(path), bucket_name, key)
        print(f"Uploaded s3://{bucket_name}/{key}")


if __name__ == "__main__":
    data = preprocess_from_s3()
    save_artifacts(data)

    print(f"\nLocal artifacts folder: {ARTIFACTS_DIR}")
    print("Train shape:", data["x_train"].shape)
    print("Validation shape:", data["x_val"].shape)
    print("Test shape:", data["x_test"].shape)