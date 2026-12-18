from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {
    "resume", "jd", "label", "source", "resume_domain", "jd_domain"
}
VALID_LABELS = {"Good Fit", "Potential Fit", "No Fit"}


def validate_dataset(frame: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    null_counts = frame[list(REQUIRED_COLUMNS)].isna().sum()
    null_counts = null_counts[null_counts > 0]
    if not null_counts.empty:
        raise ValueError(f"Missing required values: {null_counts.to_dict()}")

    labels = frame["label"].astype("string").str.strip()
    unknown = set(labels.unique()) - VALID_LABELS
    if unknown:
        raise ValueError(f"Unsupported labels: {sorted(unknown)}")


def preprocess_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    validate_dataset(frame)
    result = frame.copy()

    for column in REQUIRED_COLUMNS:
        result[column] = result[column].astype("string").str.strip()

    result["resume_chars"] = result["resume"].str.len()
    result["jd_chars"] = result["jd"].str.len()

    return result


def load_dataset(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_path = Path(data_dir)
    train_files = sorted(data_path.glob("train-*.parquet"))
    test_files = sorted(data_path.glob("test-*.parquet"))

    if not train_files:
        raise FileNotFoundError(f"No train-*.parquet files found in {data_path}")
    if not test_files:
        raise FileNotFoundError(f"No test-*.parquet files found in {data_path}")

    train = pd.concat(
        [pd.read_parquet(path) for path in train_files],
        ignore_index=True,
    )
    test = pd.concat(
        [pd.read_parquet(path) for path in test_files],
        ignore_index=True,
    )

    return preprocess_dataset(train), preprocess_dataset(test)
