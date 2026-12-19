import pandas as pd
from pathlib import Path

from training.banking.preprocess import (
    load_banking_dataset,
    preprocess_banking_dataset,
    split_banking_dataset,
)
from training.banking.evaluate import (
    evaluate_banking,
    near_duplicate_metrics,
    privacy_metrics,
    train_on_synthetic_test_on_real,
    validate_banking_dataframe,
)
from training.banking.train import load_prepared_splits, save_prepared_dataset


def test_banking_preprocessing_handles_missing_duplicates_and_dates():
    source = pd.DataFrame({
        "Transaction ID": ["T1", "T1", "T2"],
        "Transaction Date": ["2025-01-01", "2025-01-01", "2025-01-02"],
        "Transaction Amount": [100.0, 100.0, None],
        "Transaction Type": ["Purchase", "Purchase", None],
        "Account Balance": [1000.0, 1000.0, 900.0],
    })

    cleaned, metadata = preprocess_banking_dataset(source)

    assert len(cleaned) == 2
    assert cleaned["Transaction Amount"].isna().sum() == 0
    assert cleaned["Transaction Type"].isna().sum() == 0
    assert metadata["duplicates_removed"] == 1
    assert metadata["date_columns"]


def test_banking_chronological_split_is_non_overlapping():
    source = pd.DataFrame({
        "transaction_date": pd.to_datetime([
            "2025-01-01", "2025-01-02", "2025-01-03",
            "2025-01-04", "2025-01-05", "2025-01-06",
        ]),
        "transaction_amount": [10, 20, 30, 40, 50, 60],
    })

    train, val, test, metadata = split_banking_dataset(source, 0.5, 0.25, 0.25, "transaction_date")

    assert len(train) == 3
    assert len(val) == 1
    assert len(test) == 2
    assert train["transaction_date"].max() < val["transaction_date"].min()
    assert val["transaction_date"].max() < test["transaction_date"].min()
    assert metadata["split_type"] == "chronological"


def test_banking_group_split_purges_groups_crossing_time_boundaries():
    source = pd.DataFrame({
        "transaction_date": pd.to_datetime([
            "2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04",
            "2025-01-05", "2025-01-06", "2025-01-07", "2025-01-08",
        ]),
        "account_id": ["A", "B", "C", "D", "A", "E", "F", "G"],
        "transaction_amount": [10, 20, 30, 40, 50, 60, 70, 80],
    })

    train, val, test, metadata = split_banking_dataset(
        source, 0.5, 0.25, 0.25, "transaction_date", "account_id"
    )

    assert metadata["split_type"] == "chronological_group_purged"
    assert metadata["purged_group_rows"] == 2
    assert not (set(train["account_id"]) & set(val["account_id"]))
    assert not (set(train["account_id"]) & set(test["account_id"]))
    assert not (set(val["account_id"]) & set(test["account_id"]))
    assert train["transaction_date"].max() < val["transaction_date"].min()
    assert val["transaction_date"].max() < test["transaction_date"].min()


def test_split_purges_entities_that_cross_sender_and_recipient_columns():
    source = pd.DataFrame({
        "step": list(range(1, 9)),
        "nameOrig": ["A", "B", "C", "D", "E", "F", "G", "H"],
        "nameDest": ["X", "Y", "Z", "Q", "A", "R", "S", "T"],
    })

    train, val, test, metadata = split_banking_dataset(
        source,
        0.5,
        0.25,
        0.25,
        "step",
        group_columns=("nameOrig", "nameDest"),
    )

    entity_sets = {
        "train": set(train.nameOrig) | set(train.nameDest),
        "validation": set(val.nameOrig) | set(val.nameDest),
        "test": set(test.nameOrig) | set(test.nameDest),
    }
    assert metadata["purged_group_rows"] == 2
    assert not (entity_sets["train"] & entity_sets["validation"])
    assert not (entity_sets["train"] & entity_sets["test"])
    assert not (entity_sets["validation"] & entity_sets["test"])


def test_chronological_split_targets_row_proportions_without_splitting_tied_times():
    source = pd.DataFrame({
        "step": [1] * 50 + [2] * 20 + [3] * 15 + [4] * 15,
        "amount": list(range(100)),
    })

    train, val, test, metadata = split_banking_dataset(
        source, 0.70, 0.15, 0.15, "step"
    )

    assert (len(train), len(val), len(test)) == (70, 15, 15)
    assert train["step"].max() < val["step"].min()
    assert val["step"].max() < test["step"].min()
    assert metadata["actual_train_ratio"] == 0.70


def test_sensitive_identifiers_are_stably_pseudonymized():
    source = pd.DataFrame({
        "account_id": ["acct-1", "acct-1", "acct-2"],
        "account_type": ["checking", "checking", "savings"],
        "account_balance": [100.0, 100.0, 200.0],
    })

    cleaned, metadata = preprocess_banking_dataset(
        source,
        duplicates="keep",
        pseudonymization_key="test-key",
    )

    assert cleaned["account_id"].iloc[0] == cleaned["account_id"].iloc[1]
    assert cleaned["account_id"].iloc[0] != "acct-1"
    assert metadata["pseudonymized_columns"] == ["account_id"]
    assert not metadata["sensitive_identifiers_unprotected"]


def test_prepare_dataset_writes_clean_and_split_artifacts(tmp_path):
    source = pd.DataFrame({
        "transaction_date": pd.date_range("2025-01-01", periods=20),
        "transaction_amount": list(range(20)),
        "transaction_type": ["Purchase", "Refund"] * 10,
    })
    input_path = tmp_path / "banking.csv"
    source.to_csv(input_path, index=False)
    config_path = Path(__file__).parents[1] / "training" / "banking" / "config.yaml"

    written = save_prepared_dataset(str(input_path), str(config_path), str(tmp_path / "prepared"))

    assert set(written) == {"cleaned", "train", "validation", "test", "metadata"}
    assert all(Path(path).exists() for path in written.values())
    assert len(pd.read_csv(written["train"])) > 0
    assert len(pd.read_csv(written["validation"])) > 0
    assert len(pd.read_csv(written["test"])) > 0
    train, validation, test, metadata = load_prepared_splits(str(tmp_path / "prepared"))
    assert len(train) + len(validation) + len(test) == len(source)
    assert not metadata["cleaning"]["sensitive_identifiers_unprotected"]


def test_csv_loader_reservoir_samples_across_file_deterministically(tmp_path):
    source = pd.DataFrame({
        "step": list(range(1, 101)),
        "amount": [float(value) for value in range(1, 101)],
    })
    source_path = tmp_path / "large.csv"
    source.to_csv(source_path, index=False)

    sample_one = load_banking_dataset(str(source_path), max_rows=12, chunksize=9)
    sample_two = load_banking_dataset(str(source_path), max_rows=12, chunksize=9)

    assert len(sample_one) == 12
    pd.testing.assert_frame_equal(sample_one, sample_two)
    assert sample_one["step"].min() > 1
    assert sample_one["step"].max() < 100
    assert sample_one.attrs["sampling"]["rows_seen"] == 100
    assert sample_one.attrs["sampling"]["method"] == "reservoir"


def test_banking_evaluation_reports_overlap_and_validates_dates():
    real = pd.DataFrame({
        "Transaction Date": ["2025-01-01", "2025-01-02"],
        "Transaction Amount": [10.0, 20.0],
        "Transaction Type": ["Purchase", "Refund"],
    })
    synthetic = pd.DataFrame({
        "Transaction Date": ["2025-02-01", "2025-02-02"],
        "Transaction Amount": [15.0, 25.0],
        "Transaction Type": ["Purchase", "Purchase"],
    })

    metrics = evaluate_banking(real, synthetic)

    assert metrics["privacy"]["exact_overlap_count"] == 0
    assert metrics["privacy"]["exact_overlap_rate"] == 0.0
    assert metrics["structural_validation"]["passed"] is True


def test_banking_validation_detects_invalid_dates_and_types():
    synthetic = pd.DataFrame({
        "Transaction Date": ["bad-date", "2025-01-01"],
        "Transaction Amount": ["bad", float("inf")],
        "Transaction Type": ["Unknown", "Purchase"],
        "step": [0, 1.5],
    })

    result = validate_banking_dataframe(
        synthetic,
        allowed_transaction_types={"Purchase", "Refund", "Reversal"},
    )

    assert result["passed"] is False
    assert result["violation_count"] >= 4


def test_privacy_gate_reviews_an_empty_reference_split():
    real = pd.DataFrame({"amount": pd.Series(dtype=float)})
    synthetic = pd.DataFrame({"amount": [10.0]})

    metrics = privacy_metrics(real, synthetic)

    assert metrics["privacy_gate"] == "REVIEW"


def test_near_duplicate_detection_separates_exact_and_close_records():
    real = pd.DataFrame({
        "amount": [100.0, 500.0],
        "type": ["purchase", "refund"],
        "step": [1, 2],
    })
    synthetic = pd.DataFrame({
        "amount": [100.0, 102.0, 900.0],
        "type": ["purchase", "purchase", "transfer"],
        "step": [1, 1, 9],
    })

    metrics = near_duplicate_metrics(real, synthetic, threshold=0.05)

    assert metrics["exact_overlap_count"] == 1
    assert metrics["near_duplicate_count"] == 1
    assert metrics["near_duplicate_rate"] == 1 / 3


def test_near_duplicate_detection_normalizes_numeric_string_representations():
    real = pd.DataFrame({"amount": [100.0], "type": ["purchase"]})
    synthetic = pd.DataFrame({"amount": ["100"], "type": ["purchase"]})

    metrics = near_duplicate_metrics(real, synthetic)

    assert metrics["exact_overlap_count"] == 1
    assert metrics["near_duplicate_count"] == 0


def test_tstr_reports_utility_when_synthetic_and_real_targets_have_support():
    synthetic = pd.DataFrame({
        "amount": [1.0, 2.0, 8.0, 9.0] * 5,
        "type": ["purchase", "purchase", "refund", "refund"] * 5,
        "isFraud": [0, 0, 1, 1] * 5,
    })
    real_test = pd.DataFrame({
        "amount": [1.5, 2.5, 7.5, 8.5] * 3,
        "type": ["purchase", "purchase", "refund", "refund"] * 3,
        "isFraud": [0, 0, 1, 1] * 3,
    })

    metrics = train_on_synthetic_test_on_real(synthetic, real_test, "isFraud")

    assert metrics["status"] == "evaluated"
    assert metrics["task"] == "classification"
    assert "balanced_accuracy" in metrics["metrics"]
    assert "roc_auc" in metrics["metrics"]


def test_tstr_declines_to_score_when_real_test_has_only_one_class():
    synthetic = pd.DataFrame({
        "amount": [1.0, 2.0, 8.0, 9.0],
        "isFraud": [0, 0, 1, 1],
    })
    real_test = pd.DataFrame({
        "amount": [1.5, 2.5],
        "isFraud": [0, 0],
    })

    metrics = train_on_synthetic_test_on_real(synthetic, real_test, "isFraud")

    assert metrics["status"] == "insufficient_target_support"
    assert metrics["task"] == "classification"
