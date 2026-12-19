"""Train and reload the banking GReaT LoRA adapter."""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import yaml

try:
    from .preprocess import load_banking_dataset, preprocess_banking_dataset, split_banking_dataset
    from .evaluate import evaluate_banking, train_on_synthetic_test_on_real
except ImportError:
    from preprocess import load_banking_dataset, preprocess_banking_dataset, split_banking_dataset
    from evaluate import evaluate_banking, train_on_synthetic_test_on_real


APPROVED_BASE_MODEL = "tabularisai/Qwen3-0.3B-distil"


def _fp16_enabled(training_config: Dict[str, object]) -> bool:
    import torch

    return bool(training_config["fp16"] and torch.cuda.is_available())


def load_config(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config.get("base_model") != APPROVED_BASE_MODEL:
        raise ValueError(
            f"Base model must remain {APPROVED_BASE_MODEL}; received {config.get('base_model')}"
        )
    return config


def prepare_banking_splits(
    input_path: str,
    config: Dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    dataset_config = config["dataset"]
    max_rows = int(dataset_config.get("max_rows", 10000))
    raw = load_banking_dataset(
        input_path,
        max_rows=max_rows,
        random_seed=int(dataset_config.get("sampling_seed", 42)),
        chunksize=int(dataset_config.get("chunksize", 100000)),
    )
    key = os.environ.get("BANKING_PSEUDONYMIZATION_KEY")
    cleaned, cleaning_metadata = preprocess_banking_dataset(raw, pseudonymization_key=key)
    unprotected = cleaning_metadata["sensitive_identifiers_unprotected"]
    if unprotected:
        raise ValueError(
            "Sensitive identifier columns must be pseudonymized before preprocessing/training. "
            "Set BANKING_PSEUDONYMIZATION_KEY to a secret key; do not commit it."
        )
    time_column = cleaning_metadata["time_column"]
    group_column = None
    group_columns = []
    for candidate in (
        "account_id",
        "account_number",
        "customer_id",
        "name_orig",
        "name_dest",
        "sender_id",
        "recipient_id",
        "origin_account_id",
        "destination_account_id",
    ):
        normalized = candidate.replace("_", "")
        for column in cleaned.columns:
            if str(column).lower().replace("_", "").replace("-", "").replace(" ", "") == normalized:
                group_columns.append(str(column))
                if group_column is None:
                    group_column = str(column)
                break
    train_df, val_df, test_df, split_metadata = split_banking_dataset(
        cleaned,
        train_ratio=float(dataset_config["train_ratio"]),
        val_ratio=float(dataset_config["validation_ratio"]),
        test_ratio=float(dataset_config["test_ratio"]),
        date_column=time_column,
        group_column=group_column,
        group_columns=tuple(group_columns),
    )
    metadata = {
        "dataset_source_name": Path(input_path).name,
        "cleaning": cleaning_metadata,
        "splits": split_metadata,
        "time_column": time_column,
        "group_column": group_column,
        "group_columns": group_columns,
        "split_distributions": {
            split_name: {
                column: {
                    str(value): int(count)
                    for value, count in split[column].value_counts(dropna=False).items()
                }
                for column in ("type", "isFraud", "isFlaggedFraud")
                if column in split.columns
            }
            for split_name, split in (
                ("train", train_df),
                ("validation", val_df),
                ("test", test_df),
            )
        },
    }
    return train_df, val_df, test_df, metadata


def load_prepared_splits(
    prepared_dir: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    source = Path(prepared_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"Prepared dataset directory not found: {source}")
    metadata_path = source / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Prepared dataset metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    unprotected = metadata.get("cleaning", {}).get("sensitive_identifiers_unprotected", [])
    if unprotected:
        raise ValueError(f"Prepared data contains unprotected sensitive identifiers: {unprotected}")

    splits = {}
    for split_name, filename in (
        ("train", "train.csv"),
        ("validation", "validation.csv"),
        ("test", "test.csv"),
    ):
        split_path = source / filename
        if not split_path.is_file():
            raise FileNotFoundError(f"Prepared {split_name} split not found: {split_path}")
        splits[split_name] = pd.read_csv(split_path)
    expected_columns = list(splits["train"].columns)
    if any(list(frame.columns) != expected_columns for frame in splits.values()):
        raise ValueError("Prepared train, validation and test splits must have identical schemas")
    return splits["train"], splits["validation"], splits["test"], metadata


def save_prepared_dataset(
    input_path: str,
    config_path: str,
    output_dir: str,
) -> Dict[str, str]:
    config = load_config(config_path)
    train_df, val_df, test_df, metadata = prepare_banking_splits(input_path, config)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    raw_df = load_banking_dataset(
        input_path,
        max_rows=int(config["dataset"].get("max_rows", 10000)),
        random_seed=int(config["dataset"].get("sampling_seed", 42)),
        chunksize=int(config["dataset"].get("chunksize", 100000)),
    )
    cleaned, _ = preprocess_banking_dataset(
        raw_df,
        pseudonymization_key=os.environ.get("BANKING_PSEUDONYMIZATION_KEY"),
    )
    paths = {
        "cleaned": output / "cleaned.csv",
        "train": output / "train.csv",
        "validation": output / "validation.csv",
        "test": output / "test.csv",
        "metadata": output / "metadata.json",
    }
    cleaned.to_csv(paths["cleaned"], index=False)
    train_df.to_csv(paths["train"], index=False)
    val_df.to_csv(paths["validation"], index=False)
    test_df.to_csv(paths["test"], index=False)
    paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {key: str(path) for key, path in paths.items()}


def train_banking_adapter(
    input_path: Optional[str],
    config_path: str,
    resume_from: Optional[str] = None,
    prepared_dir: Optional[str] = None,
) -> str:
    if resume_from:
        raise NotImplementedError(
            "The shared TabularTrainingPipeline does not expose checkpoint resumption. "
            "Do not treat load_finetuned() as optimizer/checkpoint resume."
        )
    config = load_config(config_path)
    if prepared_dir:
        if input_path:
            raise ValueError("Specify either input_path or prepared_dir, not both")
        train_df, val_df, test_df, metadata = load_prepared_splits(prepared_dir)
    else:
        if not input_path:
            raise ValueError("An input dataset or prepared_dir is required")
        train_df, val_df, test_df, metadata = prepare_banking_splits(input_path, config)
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            "Training, validation and test splits must all be non-empty. "
            "Check dataset size, date coverage and account/customer group purging."
        )

    from flask import Flask
    try:
        from text_to_synthetic.training import TabularTrainingPipeline
    except ImportError as exc:
        raise RuntimeError(
            "The shared GReaT training dependencies are unavailable. "
            "Install the backend requirements before training."
        ) from exc

    class BankingTrainingPipeline(TabularTrainingPipeline):
        def prepare_dataset(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
            return df.copy(), pd.DataFrame(columns=df.columns)

    training_config = config["training"]
    script_dir = Path(__file__).resolve().parent
    model_root = (script_dir / config["paths"]["model_dir"]).resolve()
    model_root.mkdir(parents=True, exist_ok=True)
    app = Flask(__name__)
    app.config.update({
        "TEXT_SYNTHETIC_GENERATOR_MODEL": config["base_model"],
        "TEXT_SYNTHETIC_EPOCHS": int(training_config["epochs"]),
        "TEXT_SYNTHETIC_BATCH_SIZE": int(training_config["batch_size"]),
        "TEXT_SYNTHETIC_LEARNING_RATE": float(training_config["learning_rate"]),
    })
    with app.app_context():
        adapter_path = BankingTrainingPipeline(str(model_root)).train(train_df, "banking")

    from be_great import GReaT
    model = GReaT(
        llm=config["base_model"],
        batch_size=int(training_config["batch_size"]),
        epochs=int(training_config["epochs"]),
        fp16=_fp16_enabled(training_config),
        efficient_finetuning="lora",
    )
    model.load_finetuned(adapter_path)

    metadata.update({
        "domain": "banking",
        "artifact_type": "great_lora_adapter",
        "base_model": config["base_model"],
        "training": training_config,
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
    })
    adapter_dir = Path(adapter_path)
    (adapter_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    metrics = {
        "status": "evaluated",
        "release_approved": False,
        "validation": None,
        "test": None,
        "warnings": [],
        "not_evaluated": [
            "membership_inference",
            "sensitive_information_leakage",
            "original_GReaT_and_statistical_baseline_comparison",
        ],
        "train_on_synthetic_test_on_real": {
            "status": "not_configured",
            "reason": "Set evaluation.target_column in the banking config to run TSTR utility evaluation.",
        },
    }
    if len(val_df):
        validation_synthetic = model.sample(
            n_samples=len(val_df),
            max_length=int(training_config["max_sequence_length"]),
        )
        metrics["validation"] = evaluate_banking(val_df, validation_synthetic)
    if len(test_df):
        test_synthetic = model.sample(
            n_samples=len(test_df),
            max_length=int(training_config["max_sequence_length"]),
        )
        metrics["test"] = evaluate_banking(test_df, test_synthetic)
    if metrics["validation"] is None or metrics["test"] is None:
        metrics["status"] = "incomplete"
        metrics["warning"] = "Validation or test split was empty; release evaluation is incomplete."
    for split_name in ("validation", "test"):
        fraud_counts = metadata.get("split_distributions", {}).get(split_name, {}).get("isFraud")
        if fraud_counts and sum(
            count for label, count in fraud_counts.items() if label not in ("0", "0.0", "False")
        ) == 0:
            metrics["warnings"].append(f"{split_name} split contains no positive isFraud examples.")

    target_column = config.get("evaluation", {}).get("target_column")
    if target_column:
        if target_column in train_df.columns and target_column in test_df.columns:
            synthetic_train = model.sample(
                n_samples=len(train_df),
                max_length=int(training_config["max_sequence_length"]),
            )
            metrics["train_on_synthetic_test_on_real"] = (
                train_on_synthetic_test_on_real(
                    synthetic_train,
                    test_df,
                    str(target_column),
                )
            )
        else:
            metrics["train_on_synthetic_test_on_real"] = {
                "status": "skipped",
                "target_column": str(target_column),
                "reason": "The configured target column is missing from the real train or test split.",
            }

    metrics_path = (script_dir / config["paths"]["metrics_file"]).resolve()
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return str(adapter_dir)


def reload_banking_adapter(
    adapter_path: str,
    config_path: str,
) -> object:
    config = load_config(config_path)
    try:
        from be_great import GReaT
    except ImportError as exc:
        raise RuntimeError("be_great is required. Install dependencies before loading an adapter.") from exc
    training_config = config["training"]
    model = GReaT(
        llm=config["base_model"],
        batch_size=int(training_config["batch_size"]),
        epochs=int(training_config["epochs"]),
        fp16=_fp16_enabled(training_config),
        efficient_finetuning="lora",
    )
    model.load_finetuned(adapter_path)
    return model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or resume the Aventra Shield banking GReaT LoRA adapter")
    data_source = parser.add_mutually_exclusive_group(required=True)
    data_source.add_argument("--input", help="CSV, Excel or Parquet banking dataset")
    data_source.add_argument("--prepared-dir", help="Directory with cleaned train/validation/test CSVs and metadata")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).with_name("config.yaml")),
        help="Banking training YAML",
    )
    parser.add_argument("--resume", help="Unsupported: the shared trainer does not expose checkpoint resumption")
    parser.add_argument("--prepare-only", action="store_true", help="Clean and split the dataset without training")
    parser.add_argument("--output-dir", help="Output directory for prepared CSVs")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.prepare_only:
        if not args.input:
            build_parser().error("--prepare-only requires --input")
        config = load_config(args.config)
        default_output = (Path(__file__).resolve().parent / config["paths"]["data_dir"]).resolve()
        paths = save_prepared_dataset(args.input, args.config, args.output_dir or str(default_output))
        print(json.dumps({"prepared_paths": paths}, indent=2))
    else:
        adapter_path = train_banking_adapter(
            args.input,
            args.config,
            args.resume,
            args.prepared_dir,
        )
        print(json.dumps({"adapter_path": adapter_path}))
