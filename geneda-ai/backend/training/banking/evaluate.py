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


def _canonical_value(value: object, numeric: bool) -> object:
    if pd.isna(value):
        return ("missing",)
    if numeric:
        normalized = pd.to_numeric(value, errors="coerce")
        if not pd.isna(normalized):
            return ("number", float(normalized))
    return ("value", str(value).strip())


def near_duplicate_metrics(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    threshold: float = 0.05,
    batch_size: int = 128,
) -> Dict[str, object]:
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero")

    shared_columns = [column for column in real.columns if column in synthetic.columns]
    if not shared_columns:
        return {
            "exact_overlap_count": None,
            "near_duplicate_count": None,
            "near_duplicate_rate": None,
            "near_duplicate_threshold": threshold,
            "nearest_record_distance_mean": None,
            "reason": "No shared columns are available for overlap comparison.",
        }

    numeric_columns = {
        column: pd.api.types.is_numeric_dtype(real[column])
        for column in shared_columns
    }

    def row_key(row: tuple[object, ...]) -> tuple[object, ...]:
        return tuple(
            _canonical_value(value, numeric_columns[column])
            for column, value in zip(shared_columns, row)
        )

    real_rows = {
        row_key(row)
        for row in real[shared_columns].itertuples(index=False, name=None)
    }
    exact_matches = np.asarray([
        row_key(row) in real_rows
        for row in synthetic[shared_columns].itertuples(index=False, name=None)
    ], dtype=bool)

    nearest_distances = np.full(len(synthetic), np.nan, dtype=np.float32)
    if len(real) and len(synthetic):
        column_distances = {}
        for column in shared_columns:
            if pd.api.types.is_numeric_dtype(real[column]):
                real_values = pd.to_numeric(real[column], errors="coerce").to_numpy(
                    dtype=float,
                    na_value=np.nan,
                )
                synthetic_values = pd.to_numeric(
                    synthetic[column],
                    errors="coerce",
                ).to_numpy(dtype=float, na_value=np.nan)
                finite_real = np.isfinite(real_values)
                value_range = (
                    float(np.ptp(real_values[finite_real]))
                    if finite_real.any()
                    else 0.0
                )
                column_distances[column] = (
                    "numeric",
                    real_values,
                    synthetic_values,
                    value_range,
                )
            else:
                real_values = real[column].astype("string").fillna("").to_numpy(dtype=object)
                synthetic_values = synthetic[column].astype("string").fillna("").to_numpy(dtype=object)
                real_missing = real[column].isna().to_numpy()
                synthetic_missing = synthetic[column].isna().to_numpy()
                column_distances[column] = (
                    "categorical",
                    real_values,
                    synthetic_values,
                    real_missing,
                    synthetic_missing,
                )

        for start in range(0, len(synthetic), batch_size):
            stop = min(start + batch_size, len(synthetic))
            distances = np.zeros((stop - start, len(real)), dtype=np.float32)
            for column, values in column_distances.items():
                if values[0] == "numeric":
                    _, real_values, synthetic_values, value_range = values
                    real_missing = ~np.isfinite(real_values)
                    synthetic_missing = ~np.isfinite(synthetic_values[start:stop])
                    valid_pairs = (
                        ~synthetic_missing[:, None]
                        & ~real_missing[None, :]
                    )
                    both_missing = (
                        synthetic_missing[:, None]
                        & real_missing[None, :]
                    )
                    column_distance = np.ones_like(distances)
                    column_distance[both_missing] = 0.0
                    if value_range > 0:
                        difference = np.abs(
                            synthetic_values[start:stop, None] - real_values[None, :]
                        ) / value_range
                        column_distance[valid_pairs] = np.minimum(
                            difference[valid_pairs], 1.0
                        )
                    else:
                        equal_values = (
                            synthetic_values[start:stop, None]
                            == real_values[None, :]
                        )
                        column_distance[valid_pairs & equal_values] = 0.0
                else:
                    (
                        _,
                        real_values,
                        synthetic_values,
                        real_missing,
                        synthetic_missing,
                    ) = values
                    same_value = (
                        synthetic_values[start:stop, None]
                        == real_values[None, :]
                    )
                    both_missing = (
                        synthetic_missing[start:stop, None]
                        & real_missing[None, :]
                    )
                    column_distance = (~(same_value | both_missing)).astype(np.float32)
                distances += column_distance
            distances /= len(shared_columns)
            nearest_distances[start:stop] = distances.min(axis=1)

    near_matches = (nearest_distances <= threshold) & ~exact_matches
    near_count = int(near_matches.sum())
    duplicate_count = int(synthetic.duplicated().sum())
    return {
        "exact_overlap_count": int(exact_matches.sum()),
        "near_duplicate_count": near_count,
        "near_duplicate_rate": float(near_count / max(len(synthetic), 1)),
        "near_duplicate_threshold": threshold,
        "nearest_record_distance_mean": (
            float(np.nanmean(nearest_distances))
            if np.isfinite(nearest_distances).any()
            else None
        ),
        "generated_duplicate_count": duplicate_count,
        "generated_duplicate_rate": float(duplicate_count / max(len(synthetic), 1)),
    }


def privacy_metrics(real: pd.DataFrame, synthetic: pd.DataFrame) -> Dict[str, object]:
    duplicate_count = int(synthetic.duplicated().sum())
    near_metrics = near_duplicate_metrics(real, synthetic)
    if near_metrics["exact_overlap_count"] is None:
        return {
            **near_metrics,
            "exact_overlap_rate": None,
            "generated_duplicate_count": duplicate_count,
            "generated_duplicate_rate": float(duplicate_count / max(len(synthetic), 1)),
            "privacy_gate": "REVIEW",
        }

    exact_overlap_count = int(near_metrics["exact_overlap_count"])
    exact_overlap_rate = exact_overlap_count / max(len(synthetic), 1)
    privacy_gate = (
        "PASS"
        if len(real) > 0
        and len(synthetic) > 0
        and exact_overlap_count == 0
        and near_metrics["near_duplicate_count"] == 0
        and duplicate_count == 0
        else "REVIEW"
    )
    return {
        **near_metrics,
        "exact_overlap_count": exact_overlap_count,
        "exact_overlap_rate": float(exact_overlap_rate),
        "generated_duplicate_count": duplicate_count,
        "generated_duplicate_rate": float(duplicate_count / max(len(synthetic), 1)),
        "privacy_gate": privacy_gate,
    }


def train_on_synthetic_test_on_real(
    synthetic_train: pd.DataFrame,
    real_test: pd.DataFrame,
    target_column: str,
) -> Dict[str, object]:
    if target_column not in synthetic_train.columns or target_column not in real_test.columns:
        return {
            "status": "skipped",
            "target_column": target_column,
            "reason": "The configured target column is missing from synthetic training or real test data.",
        }

    feature_columns = [
        column
        for column in synthetic_train.columns
        if column != target_column and column in real_test.columns
    ]
    if not feature_columns:
        return {
            "status": "skipped",
            "target_column": target_column,
            "reason": "No shared feature columns are available.",
        }

    train_frame = synthetic_train[feature_columns].copy()
    test_frame = real_test[feature_columns].copy()
    numeric_features = [
        column
        for column in feature_columns
        if pd.api.types.is_numeric_dtype(synthetic_train[column])
        or pd.api.types.is_numeric_dtype(real_test[column])
    ]
    categorical_features = [
        column for column in feature_columns if column not in numeric_features
    ]
    for column in numeric_features:
        train_frame[column] = pd.to_numeric(train_frame[column], errors="coerce")
        test_frame[column] = pd.to_numeric(test_frame[column], errors="coerce")
        train_frame[column] = train_frame[column].replace([np.inf, -np.inf], np.nan)
        test_frame[column] = test_frame[column].replace([np.inf, -np.inf], np.nan)
    for column in categorical_features:
        train_frame[column] = train_frame[column].astype("string").fillna("Missing")
        test_frame[column] = test_frame[column].astype("string").fillna("Missing")

    train_target = synthetic_train[target_column]
    test_target = real_test[target_column]
    train_valid = train_target.notna()
    test_valid = test_target.notna()
    train_frame = train_frame.loc[train_valid]
    test_frame = test_frame.loc[test_valid]
    train_target = train_target.loc[train_valid]
    test_target = test_target.loc[test_valid]
    if train_frame.empty or test_frame.empty:
        return {
            "status": "insufficient_data",
            "target_column": target_column,
            "reason": "Target values are missing from the synthetic training or real test split.",
        }

    classification = (
        not pd.api.types.is_numeric_dtype(real_test[target_column])
        or max(train_target.nunique(), test_target.nunique()) <= 20
    )

    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    transformers = []
    if numeric_features:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler(with_mean=False)),
            ]),
            numeric_features,
        ))
    if categorical_features:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_features,
        ))
    preprocessor = ColumnTransformer(transformers)

    if classification:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import (
            balanced_accuracy_score,
            f1_score,
            roc_auc_score,
        )

        if (
            pd.api.types.is_numeric_dtype(real_test[target_column])
            or pd.api.types.is_numeric_dtype(synthetic_train[target_column])
        ):
            numeric_train_labels = pd.to_numeric(train_target, errors="coerce")
            numeric_test_labels = pd.to_numeric(test_target, errors="coerce")
        else:
            numeric_train_labels = pd.Series(np.nan, index=train_target.index)
            numeric_test_labels = pd.Series(np.nan, index=test_target.index)
        if numeric_train_labels.notna().all() and numeric_test_labels.notna().all():
            train_labels = numeric_train_labels.astype(float)
            test_labels = numeric_test_labels.astype(float)
        else:
            train_labels = train_target.astype(str)
            test_labels = test_target.astype(str)
        if train_labels.nunique() < 2 or test_labels.nunique() < 2:
            return {
                "status": "insufficient_target_support",
                "target_column": target_column,
                "task": "classification",
                "train_class_counts": {
                    str(label): int(count)
                    for label, count in train_labels.value_counts().items()
                },
                "test_class_counts": {
                    str(label): int(count)
                    for label, count in test_labels.value_counts().items()
                },
                "reason": "Both synthetic training and held-out real data need at least two target classes.",
            }
        if not set(test_labels.unique()).issubset(set(train_labels.unique())):
            return {
                "status": "insufficient_target_support",
                "target_column": target_column,
                "task": "classification",
                "reason": "The synthetic training data does not contain every held-out target class.",
            }

        estimator = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("estimator", estimator),
        ])
        pipeline.fit(train_frame, train_labels)
        predictions = pipeline.predict(test_frame)
        result = {
            "status": "evaluated",
            "target_column": target_column,
            "task": "classification",
            "train_rows": len(train_frame),
            "test_rows": len(test_frame),
            "metrics": {
                "balanced_accuracy": float(
                    balanced_accuracy_score(test_labels, predictions)
                ),
                "macro_f1": float(
                    f1_score(test_labels, predictions, average="macro", zero_division=0)
                ),
            },
            "warnings": [],
        }
        test_counts = test_labels.value_counts()
        if int(test_counts.min()) < 5:
            result["warnings"].append(
                "At least one held-out class has fewer than 5 examples; utility metrics are unstable."
            )
        if test_labels.nunique() == 2:
            probabilities = pipeline.predict_proba(test_frame)
            result["metrics"]["roc_auc"] = float(
                roc_auc_score(test_labels, probabilities[:, 1])
            )
        return result

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    train_values = pd.to_numeric(train_target, errors="coerce")
    test_values = pd.to_numeric(test_target, errors="coerce")
    train_valid = train_values.notna()
    test_valid = test_values.notna()
    train_frame = train_frame.loc[train_valid]
    test_frame = test_frame.loc[test_valid]
    train_values = train_values.loc[train_valid]
    test_values = test_values.loc[test_valid]
    if train_frame.empty or test_frame.empty:
        return {
            "status": "insufficient_data",
            "target_column": target_column,
            "task": "regression",
            "reason": "No valid numeric target values are available.",
        }

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("estimator", RandomForestRegressor(
            n_estimators=100,
            max_depth=8,
            random_state=42,
            n_jobs=1,
        )),
    ])
    pipeline.fit(train_frame, train_values)
    predictions = pipeline.predict(test_frame)
    metrics = {
        "mae": float(mean_absolute_error(test_values, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(test_values, predictions))),
    }
    if len(test_values) > 1:
        metrics["r2"] = float(r2_score(test_values, predictions))
    return {
        "status": "evaluated",
        "target_column": target_column,
        "task": "regression",
        "train_rows": len(train_frame),
        "test_rows": len(test_frame),
        "metrics": metrics,
        "warnings": [],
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
        valid_amount = np.isfinite(numeric_amount.to_numpy(dtype=float, na_value=np.nan))
        violations.append({
            "rule": "valid_numeric_transaction_amount",
            "count": int((~valid_amount).sum()),
        })

    balance_column = lower_columns.get("accountbalance") or lower_columns.get("balance")
    if balance_column:
        numeric_balance = pd.to_numeric(df[balance_column], errors="coerce")
        valid_balance = np.isfinite(numeric_balance.to_numpy(dtype=float, na_value=np.nan))
        violations.append({
            "rule": "valid_numeric_account_balance",
            "count": int((~valid_balance).sum()),
        })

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
