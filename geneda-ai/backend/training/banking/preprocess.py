"""Banking dataset preprocessing for GReaT fine-tuning."""

from pathlib import Path
import hashlib
import hmac
from typing import Dict, Tuple

import pandas as pd


SENSITIVE_COLUMN_PATTERNS = (
    "accountid", "accountnumber", "accountno", "customerid", "customername",
    "transactionid", "name", "email", "phone", "address", "ssn", "socialsecurity",
    "passport", "cardnumber", "cardno", "pan", "dateofbirth", "dob",
)


def load_banking_dataset(path: str) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}")
    suffix = source.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(source)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(source)
    if suffix == ".parquet":
        return pd.read_parquet(source)
    raise ValueError(f"Unsupported banking dataset format: {suffix}")


def _find_column(df: pd.DataFrame, candidates: Tuple[str, ...]) -> str | None:
    normalized = {str(column).lower().replace("_", "").replace("-", "").replace(" ", ""): column for column in df.columns}
    for candidate in candidates:
        key = candidate.lower().replace("_", "").replace("-", "").replace(" ", "")
        if key in normalized:
            return normalized[key]
    return None


def _column_key(column: object) -> str:
    return str(column).lower().replace("_", "").replace("-", "").replace(" ", "")


def _is_sensitive_identifier(column: object) -> bool:
    name = _column_key(column)
    return any(pattern in name for pattern in SENSITIVE_COLUMN_PATTERNS)


def _pseudonymize(values: pd.Series, key: str) -> pd.Series:
    key_bytes = key.encode("utf-8")

    def token(value: object) -> object:
        if pd.isna(value):
            return value
        digest = hmac.new(key_bytes, str(value).strip().encode("utf-8"), hashlib.sha256).hexdigest()
        return f"id_{digest[:24]}"

    return values.map(token)


def preprocess_banking_dataset(
    df: pd.DataFrame,
    duplicates: str = "drop",
    pseudonymization_key: str | None = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    if df is None or df.empty:
        raise ValueError("Banking dataset is empty")
    if duplicates not in {"drop", "keep"}:
        raise ValueError("duplicates must be 'drop' or 'keep'")

    cleaned = df.copy()
    missing_counts = {str(column): int(cleaned[column].isna().sum()) for column in cleaned.columns}
    duplicate_count = int(cleaned.duplicated().sum())
    if duplicates == "drop":
        cleaned = cleaned.drop_duplicates()

    date_column = _find_column(cleaned, ("transaction_date", "date", "transaction_datetime", "timestamp"))
    invalid_date_rows = 0
    if date_column:
        try:
            parsed = pd.to_datetime(cleaned[date_column], errors="coerce", format="mixed")
        except (TypeError, ValueError):
            parsed = pd.to_datetime(cleaned[date_column], errors="coerce")
        cleaned[date_column] = parsed
        invalid_date_rows = int(parsed.isna().sum())

    numeric_columns = []
    categorical_columns = []
    for column in cleaned.columns:
        if pd.api.types.is_numeric_dtype(cleaned[column]):
            numeric_columns.append(str(column))
            median = cleaned[column].median()
            if pd.isna(median):
                cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce").fillna(0)
            else:
                cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce").fillna(median)
        elif pd.api.types.is_datetime64_any_dtype(cleaned[column]):
            continue
        else:
            categorical_columns.append(str(column))
            cleaned[column] = cleaned[column].fillna("Missing").astype(str)

    sensitive_columns = [
        str(column) for column in cleaned.columns
        if _is_sensitive_identifier(column)
    ]
    pseudonymized_columns = []
    if pseudonymization_key:
        for column in sensitive_columns:
            cleaned[column] = _pseudonymize(cleaned[column], pseudonymization_key)
            pseudonymized_columns.append(column)

    if date_column:
        cleaned = cleaned.dropna(subset=[date_column])
        cleaned = cleaned.sort_values(date_column).reset_index(drop=True)
        if cleaned.empty:
            raise ValueError(f"No valid rows remain after parsing date column '{date_column}'")

    metadata = {
        "domain": "banking",
        "row_count": int(len(cleaned)),
        "column_count": int(len(cleaned.columns)),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "date_columns": [date_column] if date_column else [],
        "missing_values_before_cleaning": missing_counts,
        "duplicates_removed": duplicate_count,
        "invalid_date_rows_removed": invalid_date_rows,
        "sensitive_columns_detected": sensitive_columns,
        "pseudonymized_columns": pseudonymized_columns,
        "sensitive_identifiers_unprotected": [
            column for column in sensitive_columns if column not in pseudonymized_columns
        ],
        "schema": {str(column): str(cleaned[column].dtype) for column in cleaned.columns},
    }
    return cleaned, metadata


def split_banking_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    date_column: str | None = None,
    group_column: str | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio, val_ratio and test_ratio must sum to 1")
    if df is None or df.empty:
        raise ValueError("Cannot split an empty banking dataset")

    work = df.copy()
    if date_column and date_column in work.columns:
        work = work.sort_values(date_column).reset_index(drop=True)
        date_rank = work[date_column].rank(method="dense", pct=True)
        work["_split_partition"] = 2
        work.loc[date_rank <= train_ratio, "_split_partition"] = 0
        work.loc[(date_rank > train_ratio) & (date_rank <= train_ratio + val_ratio), "_split_partition"] = 1
        dropped_group_rows = 0
        if group_column and group_column in work.columns:
            group_keys = work[group_column].astype("object").copy()
            missing_group = group_keys.isna()
            group_keys.loc[missing_group] = [
                f"__missing_group_row_{index}" for index in work.index[missing_group]
            ]
            work["_group_key"] = group_keys
            group_partitions = work.groupby("_group_key")["_split_partition"].nunique()
            crossing_groups = group_partitions[group_partitions > 1].index
            crossing_mask = work["_group_key"].isin(crossing_groups)
            dropped_group_rows = int(crossing_mask.sum())
            work = work.loc[~crossing_mask].copy()
            split_type = "chronological_group_purged"
        else:
            split_type = "chronological"
        train_df = work.loc[work["_split_partition"] == 0].drop(columns=["_split_partition", "_group_key"], errors="ignore").copy()
        val_df = work.loc[work["_split_partition"] == 1].drop(columns=["_split_partition", "_group_key"], errors="ignore").copy()
        test_df = work.loc[work["_split_partition"] == 2].drop(columns=["_split_partition", "_group_key"], errors="ignore").copy()
    else:
        dropped_group_rows = 0
        if group_column and group_column in work.columns:
            group_keys = work[group_column].astype("object").copy()
            missing_group = group_keys.isna()
            group_keys.loc[missing_group] = [
                f"__missing_group_row_{index}" for index in work.index[missing_group]
            ]
            groups = group_keys.drop_duplicates().tolist()
            train_end = int(len(groups) * train_ratio)
            val_end = train_end + int(len(groups) * val_ratio)
            train_groups = set(groups[:train_end])
            val_groups = set(groups[train_end:val_end])
            test_groups = set(groups[val_end:])
            train_df = work.loc[group_keys.isin(train_groups)].copy()
            val_df = work.loc[group_keys.isin(val_groups)].copy()
            test_df = work.loc[group_keys.isin(test_groups)].copy()
            split_type = "group"
        else:
            train_end = int(len(work) * train_ratio)
            val_end = train_end + int(len(work) * val_ratio)
            train_df = work.iloc[:train_end].copy()
            val_df = work.iloc[train_end:val_end].copy()
            test_df = work.iloc[val_end:].copy()
            split_type = "row"

    metadata = {
        "split_type": split_type,
        "date_column": date_column,
        "group_column": group_column,
        "purged_group_rows": dropped_group_rows,
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "train_ratio": train_ratio,
        "validation_ratio": val_ratio,
        "test_ratio": test_ratio,
    }
    return train_df, val_df, test_df, metadata
