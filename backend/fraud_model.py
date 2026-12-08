"""CSV validation, model training, evaluation, and fraud scoring."""

from __future__ import annotations

import math
import re
import gc
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_NAMES = {
    "class", "label", "fraud", "is_fraud", "isfraud", "fraudulent",
    "target", "is_fraudulent", "isfraudulent", "fraud_flag", "fraudulent_flag",
}
POSITIVE_NAMES = {"1", "true", "yes", "fraud", "fraudulent", "positive", "chargeback"}
ID_NAMES = {
    "id", "transaction_id", "transactionid", "txn_id", "txnid", "trans_id", "transid",
    "trans_num", "transaction_num", "transaction_number", "transaction_no", "txn_num",
    "txn_number", "txn_no", "record_id", "row_id", "transaction_reference", "transaction_ref",
}
TRANSACTION_ID_NAMES = ID_NAMES - {"id", "record_id", "row_id"}


class DataError(ValueError):
    """A user-correctable CSV or modeling issue."""


@dataclass
class TrainedFraudModel:
    pipeline: Pipeline
    feature_columns: list[str]
    target_column: str
    positive_label: object


def _json_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value.item() if isinstance(value, np.generic) else value


def _normal(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def infer_target(columns: list[str]) -> str | None:
    for column in columns:
        if _normal(column) in TARGET_NAMES:
            return column
    return None


def _positive_label(labels: pd.Series):
    values = list(pd.unique(labels))
    # Numeric 0/1 labels are common in public transaction datasets (including
    # the classic Kaggle credit card fraud CSV).
    if len(values) == 2 and all(str(value).strip() in {"0", "0.0", "1", "1.0"} for value in values):
        return next(value for value in values if float(value) == 1.0)
    for value in values:
        if _normal(value) in POSITIVE_NAMES or _normal(value) in {"1_0", "true_1"}:
            return value
    return min(values, key=lambda value: int((labels == value).sum()))


def _prepare_features(frame: pd.DataFrame, target: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    features = frame.drop(columns=[target], errors="ignore").copy()
    features = features.loc[:, ~features.columns.astype(str).str.match(r"^Unnamed:\s*\d+$", case=False)]
    features = features.loc[:, features.nunique(dropna=False) > 1]
    if features.empty:
        raise DataError("No usable feature columns were found in this CSV.")

    # Identifiers with a unique value on almost every row tend to let a model
    # memorize records instead of learning transaction patterns.
    too_unique = [
        column for column in features.columns
        if features[column].dtype == "object"
        and features[column].nunique(dropna=True) > max(100, int(len(features) * 0.8))
    ]
    named_ids = [column for column in features.columns if _normal(column) in ID_NAMES]
    features = features.drop(columns=set(too_unique + named_ids), errors="ignore")
    if features.empty:
        raise DataError("Only identifier-like columns remain. Include transaction attributes such as amount or time.")
    return features, list(features.columns)


def build_pipeline(features: pd.DataFrame) -> Pipeline:
    numeric = list(features.select_dtypes(include=["number", "bool"]).columns)
    categorical = [column for column in features.columns if column not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
        ]), categorical))
    prep = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([
        ("features", prep),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1500, solver="liblinear")),
    ])


def _metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[False, True]).ravel()
    return {
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "falsePositiveRate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "averagePrecision": float(average_precision_score(y_true, scores)),
        "rocAuc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else None,
        "truePositive": int(tp), "falsePositive": int(fp),
        "trueNegative": int(tn), "falseNegative": int(fn),
        "flaggedCount": int(predicted.sum()),
        "fraudCount": int(y_true.sum()),
        "rowCount": int(len(y_true)),
    }


def analyze(frame: pd.DataFrame, requested_target: str | None = None) -> tuple[TrainedFraudModel, dict]:
    if frame.empty or len(frame) < 20:
        raise DataError("Upload at least 20 transaction rows to train and evaluate a model.")
    # CSV numeric columns often arrive as float64. Downcast them before making
    # train/test copies to reduce peak memory for larger uploads.
    for column in frame.select_dtypes(include=["integer", "floating"]).columns:
        dtype = frame[column].dtype
        if pd.api.types.is_float_dtype(dtype):
            frame[column] = pd.to_numeric(frame[column], downcast="float")
        else:
            frame[column] = pd.to_numeric(frame[column], downcast="integer")
    frame.replace([np.inf, -np.inf], np.nan, inplace=True)
    target = requested_target or infer_target(list(frame.columns))
    if not target or target not in frame.columns:
        raise DataError("Choose a fraud label column, such as Class, is_fraud, fraud, or label. Training needs labeled historical transactions.")
    labeled = frame if frame[target].notna().all() else frame.loc[frame[target].notna()].copy()
    labels = labeled[target]
    classes = list(pd.unique(labels))
    if len(classes) != 2:
        raise DataError(f"The target column '{target}' must contain exactly two labels, one for legitimate and one for fraud.")
    counts = labels.value_counts()
    if int(counts.min()) < 4:
        raise DataError("The less common class needs at least 4 labeled examples for a useful holdout evaluation.")

    positive = _positive_label(labels)
    y = labels.eq(positive).to_numpy(dtype=bool)
    X, columns = _prepare_features(labeled, target)
    test_count = max(int(math.ceil(len(X) * 0.2)), int(counts.min()))
    test_count = min(test_count, len(X) - 2)
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(X)), test_size=test_count, random_state=42, stratify=y,
    )

    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train, y_train)
    holdout_scores = pipeline.predict_proba(X_test)[:, 1]

    # Keep original dataframe indices so flagged rows can point back to the CSV.
    latest = labeled.iloc[idx_test]
    model = TrainedFraudModel(pipeline, columns, target, positive)
    holdout = {
        "scores": holdout_scores.astype(float).tolist(),
        "actual": y_test.astype(bool).tolist(),
        "records": latest,
        "target": target,
        "positiveLabel": _json_value(positive),
        "rowCount": len(labeled),
        "fraudCount": int(y.sum()),
        "featureCount": len(columns),
        "columns": columns,
    }
    # Keep the holdout-trained estimator for future scoring. Refitting a second
    # estimator on the entire dataset doubles the peak training memory and is
    # not needed for an honest holdout evaluation.
    del X, X_train, X_test, y_train, y_test, idx_train, idx_test, labeled
    gc.collect()
    return model, results_at_threshold(holdout, 0.5), holdout


def _record_summaries(records: pd.DataFrame, scores: list[float], actual: list[bool] | None, threshold: float, limit: int = 100) -> list[dict]:
    normalized_columns = {column: _normal(column) for column in records.columns}
    id_col = next(
        (column for column, normalized in normalized_columns.items() if normalized in TRANSACTION_ID_NAMES),
        None,
    )
    if id_col is None:
        id_col = next(
            (column for column, normalized in normalized_columns.items() if normalized in {"id", "record_id", "row_id"}),
            None,
        )
    amount_col = next((c for c in records.columns if _normal(c) in {"amount", "transaction_amount", "amt"}), None)
    time_col = next((c for c in records.columns if _normal(c) in {"time", "timestamp", "transaction_time", "date", "transaction_date"}), None)
    score_values = np.asarray(scores)
    order = [int(index) for index in np.argsort(score_values)[::-1] if score_values[index] >= threshold]
    rows = []
    for index in order[:limit]:
        record = records.iloc[index]
        source_index = records.index[index]
        source_row = int(source_index) + 2 if isinstance(source_index, (int, np.integer)) else index + 2
        raw_id = _json_value(record[id_col]) if id_col else None
        rows.append({
            "row": source_row,
            "transactionId": str(raw_id) if raw_id is not None and str(raw_id).strip() else None,
            "amount": _json_value(record[amount_col]) if amount_col else None,
            "time": _json_value(record[time_col]) if time_col else None,
            "score": float(scores[int(index)]),
            "risk": "High" if scores[int(index)] >= max(threshold, 0.8) else ("Review" if scores[int(index)] >= threshold else "Low"),
            "actualFraud": bool(actual[int(index)]) if actual is not None else None,
        })
    return rows


def results_at_threshold(analysis: dict, threshold: float) -> dict:
    if not 0.01 <= threshold <= 0.99:
        raise DataError("Threshold must be between 0.01 and 0.99.")
    y = np.asarray(analysis["actual"], dtype=bool)
    scores = np.asarray(analysis["scores"], dtype=float)
    # With no fraud cases in a holdout split, the binary metrics can still be
    # shown, but ranking metrics would be undefined.
    metrics = _metrics(y, scores, threshold)
    distribution = {
        "high": int((scores >= max(threshold, 0.8)).sum()),
        "review": int(((scores >= threshold) & (scores < max(threshold, 0.8))).sum()),
        "low": int((scores < threshold).sum()),
    }
    return {
        "threshold": threshold,
        "metrics": metrics,
        "distribution": distribution,
        "transactions": _record_summaries(analysis["records"], analysis["scores"], analysis["actual"], threshold),
        "rowCount": analysis["rowCount"],
        "fraudCount": analysis["fraudCount"],
        "featureCount": analysis["featureCount"],
        "targetColumn": analysis["target"],
        "positiveLabel": analysis["positiveLabel"],
        "holdoutCount": len(analysis["scores"]),
    }


def prepare_for_scoring(frame: pd.DataFrame, model: TrainedFraudModel) -> pd.DataFrame:
    missing = [column for column in model.feature_columns if column not in frame.columns]
    if len(missing) == len(model.feature_columns):
        raise DataError("This CSV does not contain any feature columns from the labeled dataset used to train the current model.")
    aligned = frame.reindex(columns=model.feature_columns)
    return aligned.replace([np.inf, -np.inf], np.nan)


def score_transactions(frame: pd.DataFrame, model: TrainedFraudModel, threshold: float = 0.5) -> dict:
    if frame.empty:
        raise DataError("The uploaded CSV contains no transaction rows.")
    if not 0.01 <= threshold <= 0.99:
        raise DataError("Threshold must be between 0.01 and 0.99.")
    aligned = prepare_for_scoring(frame, model)
    scores = model.pipeline.predict_proba(aligned)[:, 1].astype(float)
    flagged = scores >= threshold
    distribution = {
        "high": int((scores >= max(threshold, 0.8)).sum()),
        "review": int(((scores >= threshold) & (scores < max(threshold, 0.8))).sum()),
        "low": int((scores < threshold).sum()),
    }
    return {
        "threshold": threshold,
        "rowCount": int(len(frame)),
        "featureCount": len(model.feature_columns),
        "targetColumn": model.target_column,
        "flaggedCount": int(flagged.sum()),
        "distribution": distribution,
        "transactions": _record_summaries(frame.reset_index(drop=True), scores.tolist(), None, threshold),
    }
