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
    from .evaluate import evaluate_banking
except ImportError:
    from preprocess import load_banking_dataset, preprocess_banking_dataset, split_banking_dataset
    from evaluate import evaluate_banking


APPROVED_BASE_MODEL = "tabularisai/Qwen3-0.3B-distil"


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
    raw = load_banking_dataset(input_path)
    key = os.environ.get("BANKING_PSEUDONYMIZATION_KEY")
    cleaned, cleaning_metadata = preprocess_banking_dataset(raw, pseudonymization_key=key)
    unprotected = cleaning_metadata["sensitive_identifiers_unprotected"]
    if unprotected:
        raise ValueError(
            "Sensitive identifier columns must be pseudonymized before preprocessing/training. "
            "Set BANKING_PSEUDONYMIZATION_KEY to a secret key; do not commit it."
        )
    dataset_config = config["dataset"]
    date_column = cleaning_metadata["date_columns"][0] if cleaning_metadata["date_columns"] else None
    group_column = None
    for candidate in ("account_id", "account_number", "customer_id"):
        normalized = candidate.replace("_", "")
        for column in cleaned.columns:
            if str(column).lower().replace("_", "").replace("-", "").replace(" ", "") == normalized:
                group_column = str(column)
                break
        if group_column:
            break
    max_rows = int(dataset_config.get("max_rows", len(cleaned)))
    if len(cleaned) > max_rows:
        cleaned = cleaned.iloc[:max_rows].copy()
    train_df, val_df, test_df, split_metadata = split_banking_dataset(
        cleaned,
        train_ratio=float(dataset_config["train_ratio"]),
        val_ratio=float(dataset_config["validation_ratio"]),
        test_ratio=float(dataset_config["test_ratio"]),
        date_column=date_column,
        group_column=group_column,
    )
    metadata = {
        "cleaning": cleaning_metadata,
        "splits": split_metadata,
        "date_column": date_column,
        "group_column": group_column,
    }
    return train_df, val_df, test_df, metadata


def save_prepared_dataset(
    input_path: str,
    config_path: str,
    output_dir: str,
) -> Dict[str, str]:
    config = load_config(config_path)
    train_df, val_df, test_df, metadata = prepare_banking_splits(input_path, config)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    raw_df = load_banking_dataset(input_path)
    cleaned, _ = preprocess_banking_dataset(
        raw_df,
        pseudonymization_key=os.environ.get("BANKING_PSEUDONYMIZATION_KEY"),
    )
    max_rows = int(config["dataset"].get("max_rows", len(cleaned)))
    if len(cleaned) > max_rows:
        cleaned = cleaned.iloc[:max_rows].copy()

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
    input_path: str,
    config_path: str,
    resume_from: Optional[str] = None,
) -> str:
    if resume_from:
        raise NotImplementedError(
            "The shared TabularTrainingPipeline does not expose checkpoint resumption. "
            "Do not treat load_finetuned() as optimizer/checkpoint resume."
        )
    config = load_config(config_path)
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
        fp16=bool(training_config["fp16"]),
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
        "not_evaluated": [
            "near_duplicate_detection",
            "membership_inference",
            "sensitive_information_leakage",
            "train_on_synthetic_test_on_real_utility",
            "original_GReaT_and_statistical_baseline_comparison",
        ],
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
        fp16=bool(training_config["fp16"]),
        efficient_finetuning="lora",
    )
    model.load_finetuned(adapter_path)
    return model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or resume the Aventra Shield banking GReaT LoRA adapter")
    parser.add_argument("--input", required=True, help="CSV, Excel or Parquet banking dataset")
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
        config = load_config(args.config)
        default_output = (Path(__file__).resolve().parent / config["paths"]["data_dir"]).resolve()
        paths = save_prepared_dataset(args.input, args.config, args.output_dir or str(default_output))
        print(json.dumps({"prepared_paths": paths}, indent=2))
    else:
        adapter_path = train_banking_adapter(args.input, args.config, args.resume)
        print(json.dumps({"adapter_path": adapter_path}))
