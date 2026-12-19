"""Banking domain statistical, relationship, privacy and structural evaluation."""

from typing import Dict, Iterable

import numpy as np
import pandas as pd


def numeric_distribution_metrics(real: pd.DataFrame, synthetic: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    result = {}
    shared = [column for column in real.columns if column in synthetic.columns and pd.api.types.is_numeric_dtype(real[column])]
    for column in shared:
        real_values = pd.to_numeric(real[column], errors="coerce").dropna()
        synthetic_values = pd.to_numeric(synthetic[column], errors="coerce").dropna()
        if len(real_values) == 0 or len(synthetic_values) == 0:
            continue
        result[column] = {
            "real_mean": float(real_values.mean()),
            "synthetic_mean": float(synthetic_values.mean()),
            "real_median": float(real_values.median()),
            "synthetic_median": float(synthetic_values.median()),
            "real_std": float(real_values.std(ddof=0)),
            "synthetic_std": float(synthetic_values.std(ddof=0)),
        }
    return result


def categorical_distribution_metrics(real: pd.DataFrame, synthetic: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    result = {}
    shared = [column for column in real.columns if column in synthetic.columns and not pd.api.types.is_numeric_dtype(real[column])]
    for column in shared:
        real_counts = real[column].fillna("Missing").astype(str).value_counts(normalize=True)
        synthetic_counts = synthetic[column].fillna("Missing").astype(str).value_counts(normalize=True)
        categories = real_counts.index.union(synthetic_counts.index)
        real_prob = real_counts.reindex(categories, fill_value=0)
        synthetic_prob = synthetic_counts.reindex(categories, fill_value=0)
        result[column] = {
            "total_variation_distance": float(0.5 * np.abs(real_prob - synthetic_prob).sum()),
        }
    return result


def relationship_metrics(real: pd.DataFrame, synthetic: pd.DataFrame) -> Dict[str, float]:
    real_numeric = real.select_dtypes(include=np.number)
    synthetic_numeric = synthetic.select_dtypes(include=np.number)
    shared = [column for column in real_numeric.columns if column in synthetic_numeric.columns]
    if len(shared) < 2:
        return {"shared_numeric_columns": float(len(shared)), "correlation_mae": None}
    real_corr = real_numeric[shared].corr()
    synthetic_corr = synthetic_numeric[shared].corr()
    differences = (real_corr - synthetic_corr).abs().to_numpy().flatten()
    differences = differences[np.isfinite(differences)]
    return {
        "shared_numeric_columns": float(len(shared)),
        "correlation_mae": float(differences.mean()) if len(differences) else None,
    }


def privacy_metrics(real: pd.DataFrame, synthetic: pd.DataFrame) -> Dict[str, object]:
    shared_columns = [column for column in real.columns if column in synthetic.columns]
    if not shared_columns:
        duplicate_count = int(synthetic.duplicated().sum())
        return {
            "exact_overlap_count": None,
            "exact_overlap_rate": None,
            "generated_duplicate_count": duplicate_count,
            "generated_duplicate_rate": float(duplicate_count / max(len(synthetic), 1)),
            "privacy_gate": "REVIEW",
            "reason": "No shared columns are available for overlap comparison.",
        }
    real_rows = set(
        tuple(str(value).strip() for value in row)
        for row in real[shared_columns].itertuples(index=False, name=None)
    )
    matches = 0
    for row in synthetic[shared_columns].itertuples(index=False, name=None):
        if tuple(str(value).strip() for value in row) in real_rows:
            matches += 1
    exact_overlap_rate = matches / max(len(synthetic), 1)
    duplicate_count = int(synthetic.duplicated().sum())
    return {
        "exact_overlap_count": matches,
        "exact_overlap_rate": float(exact_overlap_rate),
        "generated_duplicate_count": duplicate_count,
        "generated_duplicate_rate": float(duplicate_count / max(len(synthetic), 1)),
        "privacy_gate": "PASS" if exact_overlap_rate == 0 and duplicate_count == 0 else "REVIEW",
    }


def validate_banking_dataframe(
    df: pd.DataFrame,
    allowed_transaction_types: Iterable[str] | None = None,
) -> Dict[str, object]:
    violations = []
    if df is None or df.empty:
        return {
            "passed": False,
            "violation_count": 1,
            "violations": [{"rule": "non_empty_dataset", "count": 1}],
        }
    lower_columns = {str(column).lower().replace("_", "").replace("-", "").replace(" ", ""): column for column in df.columns}

    date_column = lower_columns.get("transactiondate") or lower_columns.get("date")
    if date_column:
        try:
            parsed = pd.to_datetime(df[date_column], errors="coerce", format="mixed")
        except (TypeError, ValueError):
            parsed = pd.to_datetime(df[date_column], errors="coerce")
        violations.append({"rule": "valid_transaction_dates", "count": int(parsed.isna().sum())})

    step_column = lower_columns.get("step") or lower_columns.get("timestep")
    if step_column:
        step_values = pd.to_numeric(df[step_column], errors="coerce")
        invalid_step = step_values.isna() | (step_values <= 0) | (step_values % 1 != 0)
        violations.append({"rule": "positive_integer_time_step", "count": int(invalid_step.sum())})

    amount_column = lower_columns.get("transactionamount") or lower_columns.get("amount")
    if amount_column:
        numeric_amount = pd.to_numeric(df[amount_column], errors="coerce")
        violations.append({"rule": "valid_numeric_transaction_amount", "count": int(numeric_amount.isna().sum())})

    balance_column = lower_columns.get("accountbalance") or lower_columns.get("balance")
    if balance_column:
        numeric_balance = pd.to_numeric(df[balance_column], errors="coerce")
        violations.append({"rule": "valid_numeric_account_balance", "count": int(numeric_balance.isna().sum())})

    transaction_type_column = lower_columns.get("transactiontype") or lower_columns.get("type")
    if transaction_type_column and allowed_transaction_types:
        invalid = ~df[transaction_type_column].astype(str).isin(set(allowed_transaction_types))
        violations.append({"rule": "valid_transaction_type", "count": int(invalid.sum())})

    violation_count = sum(int(item["count"]) for item in violations)
    return {"passed": violation_count == 0, "violation_count": violation_count, "violations": violations}


def evaluate_banking(real: pd.DataFrame, synthetic: pd.DataFrame) -> Dict[str, object]:
    shared_columns = [column for column in real.columns if column in synthetic.columns]
    schema_valid = list(real.columns) == list(synthetic.columns)
    return {
        "schema": {
            "valid": schema_valid,
            "real_columns": [str(column) for column in real.columns],
            "synthetic_columns": [str(column) for column in synthetic.columns],
            "shared_column_count": len(shared_columns),
        },
        "statistical_fidelity": {
            "numeric": numeric_distribution_metrics(real, synthetic),
            "categorical": categorical_distribution_metrics(real, synthetic),
        },
        "relationship_fidelity": relationship_metrics(real, synthetic),
        "privacy": privacy_metrics(real, synthetic),
        "structural_validation": validate_banking_dataframe(synthetic),
    }
