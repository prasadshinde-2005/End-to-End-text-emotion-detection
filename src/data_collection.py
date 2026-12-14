import pandas as pd 
import argparse
from contextlib import closing
from io import BytesIO

import boto3
import pandas as pd
from datasets import load_dataset


BUCKET_NAME = "sp-emotion029"
AWS_REGION = "ap-southeast-1"
RAW_PREFIX = "data/raw"

SPLIT_SIZES = {"train": 16000, "validation": 2000, "test": 2000}
LABEL_NAMES = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def collect_data():
    # Use the original splits and row order from Colab.
    dataset = load_dataset("dair-ai/emotion", "split")
    frames = {}

    for split, size in SPLIT_SIZES.items():
        if list(dataset[split].features["label"].names) != LABEL_NAMES:
            raise ValueError(f"{split}: label mapping differs from Colab.")

        frame = dataset[split].to_pandas()[["text", "label"]]
        if len(frame) != size or frame.isna().any().any():
            raise ValueError(f"{split}: expected {size} rows without missing values.")
        if not frame["label"].isin(range(len(LABEL_NAMES))).all():
            raise ValueError(f"{split}: expected integer label IDs from 0 to 5.")

        # Leave the text unchanged. TextVectorization belongs in preprocessing.
        frames[split] = frame.astype({"text": str, "label": "int64"})
        print(f"{split}: {len(frame):,} rows")

    return frames


def read_existing_csv(s3, key):
    try:
        response = s3.get_object(Bucket=BUCKET_NAME, Key=key)
    except s3.exceptions.NoSuchKey:
        return None

    with closing(response["Body"]) as body:
        return pd.read_csv(
            BytesIO(body.read()),
            dtype={"text": str, "label": "int64"},
            keep_default_na=False,
        )


def main(check_only=False):
    frames = collect_data()
    s3 = boto3.client("s3", region_name=AWS_REGION)
    missing = []
    different = []

    # Check all three files before uploading anything.
    for split, frame in frames.items():
        key = f"{RAW_PREFIX}/{split}.csv"
        existing = read_existing_csv(s3, key)
        if existing is None:
            print(f"MISSING  {key}")
            missing.append(split)
        elif existing.equals(frame):
            print(f"MATCH    {key}")
        else:
            print(f"DIFFERENT  {key} (check columns, values and row order)")
            different.append(split)

    if different:
        raise SystemExit("Existing data differs from Hugging Face. No files were written.")
    if check_only and missing:
        raise SystemExit("Some files are missing. Run without --check-only to upload them.")

    for split in missing:
        key = f"{RAW_PREFIX}/{split}.csv"
        csv_bytes = frames[split].to_csv(index=False, lineterminator="\n").encode("utf-8")
        s3.put_object(
            Bucket=BUCKET_NAME,
            Key=key,
            Body=csv_bytes,
            ContentType="text/csv; charset=utf-8",
            IfNoneMatch="*",  # Protect a file created since the initial check.
        )
        print(f"UPLOADED  s3://{BUCKET_NAME}/{key}")

    print(f"All three raw CSVs are ready at s3://{BUCKET_NAME}/{RAW_PREFIX}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect and compare raw emotion data on S3.")
    parser.add_argument("--check-only", action="store_true", help="Compare without uploading.")
    main(check_only=parser.parse_args().check_only)

