from pathlib import Path
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


class DatasetError(ValueError):
    """Raised when an uploaded CSV cannot support the configured analysis."""


TARGET = "success"
MAX_MODEL_ROWS = 12000
NUMERIC_FEATURES = ("iyear", "imonth", "summary_sentiment")
CATEGORICAL_FEATURES = ("region", "attacktype1", "targtype1", "suicide")
SOURCE_FEATURES = NUMERIC_FEATURES[:-1] + CATEGORICAL_FEATURES + ("summary",)


@lru_cache(maxsize=1)
def _sentiment_analyzer():
    return SentimentIntensityAnalyzer()


def analyze_text_sentiment(text):
    scores = _sentiment_analyzer().polarity_scores(text)
    compound = scores["compound"]
    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"
    return {"label": label, **scores}


def _read_csv(csv_path, **options):
    try:
        return pd.read_csv(csv_path, encoding="utf-8-sig", **options)
    except UnicodeDecodeError:
        return pd.read_csv(csv_path, encoding="cp1252", **options)


def _read_dataset(csv_path):
    try:
        headers = _read_csv(csv_path, nrows=0).columns
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise DatasetError("The uploaded file is empty or is not a readable CSV.") from error

    header_lookup = {str(column).strip().lower(): column for column in headers}
    if TARGET not in header_lookup:
        raise DatasetError("This dataset must contain a 'success' target column.")

    selected = [
        header_lookup[name]
        for name in (TARGET, *SOURCE_FEATURES)
        if name in header_lookup
    ]
    try:
        data = _read_csv(csv_path, usecols=selected, low_memory=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise DatasetError("The uploaded file is empty or is not a readable CSV.") from error
    data.columns = [str(column).strip().lower() for column in data.columns]

    for column in data.columns:
        if column != "summary":
            data[column] = data[column].replace(r"^\s*$", np.nan, regex=True)
    available = [name for name in SOURCE_FEATURES if name in data.columns]
    if not available:
        raise DatasetError(
            "The dataset needs at least one supported feature: iyear, imonth, "
            "region, attacktype1, targtype1, suicide, or summary."
        )
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET]).copy()
    data[TARGET] = data[TARGET].astype(int)
    if data.empty or data[TARGET].nunique() < 2:
        raise DatasetError("The 'success' column must contain at least two target classes.")
    total_rows = len(data)
    sampled = total_rows > MAX_MODEL_ROWS
    if data[TARGET].value_counts().min() < 2:
        raise DatasetError("Each success class needs at least two rows for a train/test split.")
    if sampled:
        try:
            data, _ = train_test_split(
                data,
                train_size=MAX_MODEL_ROWS,
                random_state=42,
                stratify=data[TARGET],
            )
        except ValueError as error:
            raise DatasetError(
                "The dataset is too large to sample while preserving every success class. "
                "Provide more labeled rows for each class."
            ) from error
        if data[TARGET].value_counts().min() < 2:
            raise DatasetError(
                "The dataset is too large to sample while preserving every success class. "
                "Provide more labeled rows for each class."
            )

    for column in ("iyear", "imonth"):
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    if "summary" in data:
        data["summary_sentiment"] = data["summary"].fillna("").map(
            lambda text: analyze_text_sentiment(str(text))["compound"]
        )
    else:
        data["summary_sentiment"] = 0.0
    feature_columns = [
        column
        for column in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
        if column in data.columns or column == "summary_sentiment"
    ]
    data = data[feature_columns + [TARGET]].replace({np.inf: np.nan, -np.inf: np.nan})
    data = data.dropna(subset=feature_columns, how="all")
    if len(data) < 4:
        raise DatasetError("At least four rows with usable feature values are required.")
    data.attrs["sampled"] = sampled
    data.attrs["total_rows"] = total_rows
    return data, feature_columns


def _make_pipeline(feature_columns, neighbors):
    numeric = [name for name in NUMERIC_FEATURES if name in feature_columns]
    categorical = [name for name in CATEGORICAL_FEATURES if name in feature_columns]
    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )
    preprocessing = ColumnTransformer(transformers)
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("classifier", KNeighborsClassifier(n_neighbors=neighbors)),
        ]
    )


def _metrics(actual, predicted):
    return {
        "accuracy": round(float(accuracy_score(actual, predicted)), 4),
        "precision": round(float(precision_score(actual, predicted, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(actual, predicted, average="weighted", zero_division=0)), 4),
        "f1": round(float(f1_score(actual, predicted, average="weighted", zero_division=0)), 4),
    }


def _save_graph(path, train_metrics, test_metrics, y_train, train_predictions, y_test, test_predictions):
    labels = sorted(set(y_train) | set(train_predictions) | set(y_test) | set(test_predictions))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    names = list(train_metrics)
    positions = np.arange(len(names))
    width = 0.36
    axes[0].bar(positions - width / 2, [train_metrics[key] for key in names], width, label="Training")
    axes[0].bar(positions + width / 2, [test_metrics[key] for key in names], width, label="Testing")
    axes[0].set_xticks(positions, [key.title() for key in names])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Training vs testing metrics")
    axes[0].legend()
    for axis, actual, predicted, title in (
        (axes[1], y_train, train_predictions, "Training confusion matrix"),
        (axes[2], y_test, test_predictions, "Testing confusion matrix"),
    ):
        matrix = confusion_matrix(actual, predicted, labels=labels)
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_title(title)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_xticks(range(len(labels)), labels)
        axis.set_yticks(range(len(labels)), labels)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate(csv_path, output_dir, test_size=0.2, neighbors=5):
    data, feature_columns = _read_dataset(csv_path)
    sampled = data.attrs.get("sampled", False)
    total_rows = data.attrs.get("total_rows", len(data))
    features = data[feature_columns]
    target = data[TARGET]
    stratify = target if target.value_counts().min() >= 2 else None
    try:
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=test_size,
            random_state=42,
            stratify=stratify,
        )
    except ValueError as error:
        raise DatasetError(
            "The dataset is too small for this testing percentage. Add more labeled rows."
        ) from error

    model = _make_pipeline(feature_columns, min(neighbors, len(x_train)))
    try:
        model.fit(x_train, y_train)
        train_predictions = model.predict(x_train)
        test_predictions = model.predict(x_test)
    except ValueError as error:
        raise DatasetError(f"KNN could not train on these feature values: {error}") from error

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "knn_model.joblib")
    training = x_train.copy()
    training[TARGET] = y_train
    testing = x_test.copy()
    testing[TARGET] = y_test
    training.to_csv(output_dir / "training.csv", index=False)
    testing.to_csv(output_dir / "testing.csv", index=False)
    train_metrics = _metrics(y_train, train_predictions)
    test_metrics = _metrics(y_test, test_predictions)
    _save_graph(
        output_dir / "knn_results.png",
        train_metrics,
        test_metrics,
        y_train.to_numpy(),
        train_predictions,
        y_test.to_numpy(),
        test_predictions,
    )

    return {
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "train_rows": len(training),
        "test_rows": len(testing),
        "total_rows": total_rows,
        "sampled": sampled,
        "feature_names": feature_columns,
        "target_name": TARGET,
    }
