from io import BytesIO

import boto3
import pandas as pd
from datasets import load_dataset

BUCKET_NAME = "sp-emotion029"
AWS_REGION = "ap-southeast-1"


def print_raw_metadata(df, key):
    print(f"\n--- {key} ---")
    print(f"Rows: {len(df):,} | Columns: {len(df.columns)}")

    print("\nColumn types:")
    print(df.dtypes.to_string())

    print("\nBlank text rows:", df["text"].str.strip().eq("").sum())
    print("Duplicate rows:", df.duplicated().sum())

    print("\nRows per emotion label:")
    print(df["label"].value_counts().sort_index().to_string())

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))


def main():
    session = boto3.Session(
        profile_name="emotion-project",
        region_name="ap-southeast-1"
    )  

    s3 = session.client("s3")

    sts = session.client("sts")
    print("Current AWS User:", sts.get_caller_identity()["Arn"])


    dataset = load_dataset("dair-ai/emotion", "split", streaming=True)

    for split in ("train", "validation", "test"):
        key = f"data/raw/{split}.csv"

        df = pd.DataFrame.from_records(
            list(dataset[split]), columns=["text", "label"]
        )

        print_raw_metadata(df, key)

        with BytesIO() as buffer:
            df.to_csv(buffer, index=False, encoding="utf-8")
            s3.put_object(
                Bucket=BUCKET_NAME,
                Key=key,
                Body=buffer.getvalue(),
                ContentType="text/csv; charset=utf-8",
            )

        print(f"\nUploaded {len(df):,} rows to s3://{BUCKET_NAME}/{key}")


if __name__ == "__main__":
    main()