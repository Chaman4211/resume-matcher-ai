import pandas as pd
import pytest

from matcher.dataset import load_dataset, preprocess_dataset, validate_dataset


@pytest.fixture
def sample_frame():
    return pd.DataFrame({
        "resume": ["  Python developer with SQL skills  ", "Data analyst"],
        "jd": ["  Python and SQL required  ", "Experience with dashboards"],
        "label": ["Good Fit", "Potential Fit"],
        "source": ["generated_smart", "generated_smart"],
        "resume_domain": ["software", "data"],
        "jd_domain": ["software", "data"],
    })


def test_validate_dataset_accepts_expected_schema(sample_frame):
    validate_dataset(sample_frame)


def test_validate_dataset_rejects_missing_column(sample_frame):
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataset(sample_frame.drop(columns=["jd_domain"]))


def test_validate_dataset_rejects_missing_values(sample_frame):
    sample_frame.loc[0, "resume"] = None
    with pytest.raises(ValueError, match="Missing required values"):
        validate_dataset(sample_frame)


def test_validate_dataset_rejects_unknown_label(sample_frame):
    sample_frame.loc[0, "label"] = "Shortlisted"
    with pytest.raises(ValueError, match="Unsupported labels"):
        validate_dataset(sample_frame)


def test_preprocess_dataset_cleans_text_without_mutating_input(sample_frame):
    processed = preprocess_dataset(sample_frame)

    assert processed.loc[0, "resume"] == "Python developer with SQL skills"
    assert processed.loc[0, "jd"] == "Python and SQL required"
    assert processed.loc[0, "resume_chars"] == 32
    assert "resume_chars" not in sample_frame.columns
    assert sample_frame.loc[0, "resume"].startswith("  ")


def test_load_dataset_reads_parquet_splits(tmp_path, sample_frame):
    sample_frame.iloc[:1].to_parquet(tmp_path / "train-00000.parquet")
    sample_frame.iloc[1:].to_parquet(tmp_path / "train-00001.parquet")
    sample_frame.iloc[:1].to_parquet(tmp_path / "test-00000.parquet")

    train, test = load_dataset(tmp_path)

    assert len(train) == 2
    assert len(test) == 1
    assert list(train["label"]) == ["Good Fit", "Potential Fit"]
    assert "resume_chars" in train.columns


def test_load_dataset_requires_train_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="No train"):
        load_dataset(tmp_path)
