"""Banking dataset preprocessing for GReaT fine-tuning."""

from pathlib import Path
import hashlib
import hmac
from typing import Dict, Tuple

import numpy as np
import pandas as pd


SENSITIVE_COLUMN_PATTERNS = (
    "accountid", "accountnumber", "accountno", "customerid", "customername",
    "transactionid", "name", "email", "phone", "address", "ssn", "socialsecurity",
    "passport", "cardnumber", "cardno", "pan", "dateofbirth", "dob",
)


def load_banking_dataset(
    path: str,
    max_rows: int | None = None,
    random_seed: int = 42,
    chunksize: int = 100_000,
) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}")
    suffix = source.suffix.lower()
    if suffix == ".csv":
        if max_rows is None:
            return pd.read_csv(source)
        if max_rows < 1:
            raise ValueError("max_rows must be greater than zero")
        if chunksize < 1:
            raise ValueError("chunksize must be greater than zero")

        rng = np.random.default_rng(random_seed)
        reservoir = None
        rows_seen = 0
        for chunk in pd.read_csv(source, chunksize=chunksize):
            if reservoir is None:
                reservoir = chunk.iloc[:0].copy()
            global_indices = np.arange(rows_seen, rows_seen + len(chunk))
            initial_positions = np.flatnonzero(global_indices < max_rows)
            if len(initial_positions):
                reservoir = pd.concat(
                    [reservoir, chunk.iloc[initial_positions]],
                    ignore_index=True,
                )

            later_positions = np.flatnonzero(global_indices >= max_rows)
            if len(later_positions):
                later_indices = global_indices[later_positions]
                slots = (rng.random(len(later_positions)) * (later_indices + 1)).astype(np.int64)
                accepted = np.flatnonzero(slots < max_rows)
                if len(accepted):
                    accepted_slots = slots[accepted]
                    keep_last = ~pd.Series(accepted_slots).duplicated(keep="last").to_numpy()
                    replace_positions = later_positions[accepted[keep_last]]
                    replace_slots = accepted_slots[keep_last]
                    reservoir.iloc[replace_slots, :] = chunk.iloc[replace_positions].to_numpy()
            rows_seen += len(chunk)

        if reservoir is None:
            raise ValueError(f"Dataset contains no rows: {source}")
        reservoir.attrs["sampling"] = {
            "method": "reservoir" if rows_seen > max_rows else "none",
            "rows_seen": rows_seen,
            "rows_selected": len(reservoir),
            "max_rows": max_rows,
            "random_seed": random_seed,
        }
        return reservoir
    if suffix in (".xlsx", ".xls"):
        dataset = pd.read_excel(source)
    elif suffix == ".parquet":
        dataset = pd.read_parquet(source)
    else:
        raise ValueError(f"Unsupported banking dataset format: {suffix}")
    if max_rows is not None and len(dataset) > max_rows:
        dataset = dataset.sample(n=max_rows, random_state=random_seed).copy()
    dataset.attrs["sampling"] = {
        "method": "random" if max_rows is not None and len(dataset) > max_rows else "none",
        "rows_seen": len(dataset),
        "rows_selected": len(dataset),
        "max_rows": max_rows,
        "random_seed": random_seed,
    }
    return dataset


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


def _purge_cross_partition_entities(
    df: pd.DataFrame,
    entity_columns: Tuple[str, ...],
) -> Tuple[pd.DataFrame, int]:
    entity_records = []
    for column in entity_columns:
        valid_entity = (
            df[column].notna()
            & df[column].astype(str).str.strip().ne("")
            & df[column].astype(str).str.strip().ne("Missing")
        )
        entity_records.append(
            pd.DataFrame({
                "entity": df.loc[valid_entity, column].to_numpy(),
                "partition": df.loc[valid_entity, "_split_partition"].to_numpy(),
            })
        )
    if not entity_records:
        return df, 0
    identified = pd.concat(entity_records, ignore_index=True).drop_duplicates()
    partition_counts = identified.groupby("entity")["partition"].nunique()
    crossing_entities = set(partition_counts[partition_counts > 1].index)

    crossing_rows = pd.Series(False, index=df.index)
    for column in entity_columns:
        crossing_rows |= df[column].isin(crossing_entities)
    return df.loc[~crossing_rows].copy(), int(crossing_rows.sum())


def preprocess_banking_dataset(
    df: pd.DataFrame,
    duplicates: str = "drop",
    pseudonymization_key: str | None = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    if df is None or df.empty:
        raise ValueError("Banking dataset is empty")
    if duplicates not in {"drop", "keep"}:
        raise ValueError("duplicates must be 'drop' or 'keep'")

    sampling_metadata = df.attrs.get("sampling", {})
    cleaned = df.copy()
    missing_counts = {str(column): int(cleaned[column].isna().sum()) for column in cleaned.columns}
    duplicate_count = int(cleaned.duplicated().sum())
    if duplicates == "drop":
        cleaned = cleaned.drop_duplicates()

    date_column = _find_column(cleaned, ("transaction_date", "date", "transaction_datetime", "timestamp"))
    time_column = date_column or _find_column(
        cleaned,
        ("step", "time_step", "transaction_step"),
    )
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
    elif time_column:
        cleaned = cleaned.sort_values(time_column).reset_index(drop=True)

    metadata = {
        "domain": "banking",
        "row_count": int(len(cleaned)),
        "column_count": int(len(cleaned.columns)),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "date_columns": [date_column] if date_column else [],
        "time_column": time_column,
        "sampling": sampling_metadata,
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
    group_columns: Tuple[str, ...] | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio, val_ratio and test_ratio must sum to 1")
    if df is None or df.empty:
        raise ValueError("Cannot split an empty banking dataset")

    work = df.copy()
    entity_columns = tuple(
        column for column in dict.fromkeys(
            (group_column,) + tuple(group_columns or ())
        )
        if column and column in work.columns
    )
    if date_column and date_column in work.columns:
        work = work.sort_values(date_column).reset_index(drop=True)
        time_counts = work.groupby(date_column, sort=True, dropna=False).size()
        if len(time_counts) < 3:
            raise ValueError("Chronological splitting needs at least three distinct time values")
        cumulative_rows = time_counts.cumsum().to_numpy()
        train_target = len(work) * train_ratio
        validation_target = len(work) * (train_ratio + val_ratio)
        train_boundaries = np.arange(1, len(time_counts) - 1)
        train_cut = int(
            train_boundaries[
                np.argmin(np.abs(cumulative_rows[train_boundaries - 1] - train_target))
            ]
        )
        validation_boundaries = np.arange(train_cut + 1, len(time_counts))
        validation_cut = int(
            validation_boundaries[
                np.argmin(
                    np.abs(cumulative_rows[validation_boundaries - 1] - validation_target)
                )
            ]
        )
        time_codes = pd.Categorical(
            work[date_column],
            categories=time_counts.index,
            ordered=True,
        ).codes
        work["_split_partition"] = 2
        work.loc[time_codes < train_cut, "_split_partition"] = 0
        work.loc[(time_codes >= train_cut) & (time_codes < validation_cut), "_split_partition"] = 1
        dropped_group_rows = 0
        if entity_columns:
            work, dropped_group_rows = _purge_cross_partition_entities(work, entity_columns)
            split_type = "chronological_group_purged"
        else:
            split_type = "chronological"
        train_df = work.loc[work["_split_partition"] == 0].drop(columns="_split_partition").copy()
        val_df = work.loc[work["_split_partition"] == 1].drop(columns="_split_partition").copy()
        test_df = work.loc[work["_split_partition"] == 2].drop(columns="_split_partition").copy()
    else:
        dropped_group_rows = 0
        if len(entity_columns) == 1:
            group_column = entity_columns[0]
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
        elif entity_columns:
            train_end = int(len(work) * train_ratio)
            val_end = train_end + int(len(work) * val_ratio)
            work["_split_partition"] = 2
            work.iloc[:train_end, work.columns.get_loc("_split_partition")] = 0
            work.iloc[train_end:val_end, work.columns.get_loc("_split_partition")] = 1
            work, dropped_group_rows = _purge_cross_partition_entities(work, entity_columns)
            train_df = work.loc[work["_split_partition"] == 0].drop(columns="_split_partition").copy()
            val_df = work.loc[work["_split_partition"] == 1].drop(columns="_split_partition").copy()
            test_df = work.loc[work["_split_partition"] == 2].drop(columns="_split_partition").copy()
            split_type = "group_purged"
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
        "time_column": date_column,
        "group_column": group_column,
        "group_columns": list(entity_columns),
        "purged_group_rows": dropped_group_rows,
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "train_ratio": train_ratio,
        "validation_ratio": val_ratio,
        "test_ratio": test_ratio,
        "actual_train_ratio": len(train_df) / len(work),
        "actual_validation_ratio": len(val_df) / len(work),
        "actual_test_ratio": len(test_df) / len(work),
    }
    return train_df, val_df, test_df, metadata
