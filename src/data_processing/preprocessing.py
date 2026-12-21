import pandas as pd
import numpy as np
import os


# Dataset paths
RAW_PATH = "Dataset/raw/Dataset.csv"

PROCESSED_PATH = "Dataset/processed"

OUTPUT_PATH = os.path.join(
    PROCESSED_PATH,
    "netflix_cleaned.csv"
)


def load_dataset():

    df = pd.read_csv(RAW_PATH)

    print("\nDataset Loaded Successfully")

    print("Shape:", df.shape)

    return df


def inspect_dataset(df):

    print("\nDataset Information")

    print(df.info())

    print("\nFirst 5 Records")

    print(df.head())

    print("\nMissing Values")

    print(df.isnull().sum())

    print("\nDuplicate Records")

    print(df.duplicated().sum())


def clean_dataset(df):

    # Remove whitespace
    text_columns = df.select_dtypes(
        include=["object"]
    ).columns

    for col in text_columns:

        df[col] = df[col].str.strip()

    # Handle missing placeholders
    df.replace(
        ["Not Given", ""],
        np.nan,
        inplace=True
    )

    # Remove duplicate content
    duplicate_columns = [
        col for col in df.columns
        if col != "show_id"
    ]

    df.drop_duplicates(
        subset=duplicate_columns,
        keep="first",
        inplace=True
    )

    # Missing value treatment
    df["director"] = df["director"].fillna("Unknown")

    df["country"] = df["country"].fillna("Unknown")

    # Date conversion
    df["date_added"] = pd.to_datetime(
        df["date_added"],
        errors="coerce"
    )

    # Duration feature extraction
    df["duration_value"] = (
        df["duration"]
        .str.extract(r"(\d+)")
        .astype(float)
    )

    df["duration_unit"] = (
        df["duration"]
        .str.extract(r"([A-Za-z]+)")
    )

    return df


def save_dataset(df):

    os.makedirs(
        PROCESSED_PATH,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nCleaned Dataset Saved Successfully")

    print("Final Shape:", df.shape)


def main():

    df = load_dataset()

    inspect_dataset(df)

    df = clean_dataset(df)

    print("\nFinal Missing Values")

    print(df.isnull().sum())

    save_dataset(df)


if __name__ == "__main__":

    main()