import re
from io import StringIO
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline


class TerrorismDatasetError(ValueError):
    """Raised when a labeled message dataset cannot train the classifier."""


def _normalize_message(message):
    message = re.sub(r"https?://\S+|www\.\S+", " URL ", str(message))
    message = re.sub(r"(?<!\w)@\w+", " USER ", message)
    return message


def _metrics(actual, predicted, positive_label):
    return {
        "accuracy": round(float(accuracy_score(actual, predicted)), 4),
        "precision": round(
            float(
                precision_score(
                    actual, predicted, pos_label=positive_label, zero_division=0
                )
            ),
            4,
        ),
        "recall": round(
            float(recall_score(actual, predicted, pos_label=positive_label, zero_division=0)),
            4,
        ),
        "f1": round(
            float(f1_score(actual, predicted, pos_label=positive_label, zero_division=0)),
            4,
        ),
    }


def _save_graph(path, train_metrics, test_metrics, actual, predicted):
    names = list(train_metrics)
    positions = np.arange(len(names))
    width = 0.36
    class_names = sorted(set(actual) | set(predicted))
    labels = [DISPLAY_LABELS[name] for name in class_names]
    matrix = confusion_matrix(actual, predicted, labels=class_names)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(
        positions - width / 2,
        [train_metrics[name] for name in names],
        width,
        label="Training",
    )
    axes[0].bar(
        positions + width / 2,
        [test_metrics[name] for name in names],
        width,
        label="Testing",
    )
    axes[0].set_xticks(positions, [name.title() for name in names])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Score")
    axes[0].set_title("KNN training vs testing metrics")
    axes[0].legend()

    image = axes[1].imshow(matrix, cmap="Blues")
    axes[1].set_title("Testing confusion matrix")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_xticks(range(len(labels)), labels)
    axes[1].set_yticks(range(len(labels)), labels)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axes[1].text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


LABEL_ALIASES = {
    "terrorism": "terrorism",
    "not_terrorism": "not_terrorism",
    "non_terrorism": "not_terrorism",
    "pro_isis": "pro_isis",
    "anti_isis": "anti_isis",
    "sarcastic": "sarcastic",
    "not_sarcastic": "not_sarcastic",
    "0": "0",
    "1": "1",
}

SARCASM_LABEL_ALIASES = {
    "0": "not_sarcastic",
    "0.0": "not_sarcastic",
    "false": "not_sarcastic",
    "1": "sarcastic",
    "1.0": "sarcastic",
    "true": "sarcastic",
}

DISPLAY_LABELS = {
    "not_terrorism": "Not terrorism",
    "terrorism": "Terrorism",
    "anti_isis": "Anti-ISIS",
    "pro_isis": "Pro-ISIS",
    "not_sarcastic": "Not sarcastic",
    "sarcastic": "Sarcastic",
    "0": "0",
    "1": "1",
}


def has_message_label_columns(csv_path):
    try:
        try:
            columns = pd.read_csv(csv_path, nrows=0, encoding="utf-8-sig").columns
        except UnicodeDecodeError:
            columns = pd.read_csv(csv_path, nrows=0, encoding="cp1252").columns
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise TerrorismDatasetError(
            "The uploaded file is empty or is not a readable CSV."
        ) from error
    normalized = {str(column).strip().lower() for column in columns}
    return bool({"message", "text", "tweet", "headline"} & normalized) and bool(
        {"label", "labels", "is_sarcastic"} & normalized
    )


def _read_dataset(csv_source):
    try:
        try:
            data = pd.read_csv(csv_source, encoding="utf-8-sig")
        except UnicodeDecodeError:
            if hasattr(csv_source, "seek"):
                csv_source.seek(0)
            data = pd.read_csv(csv_source, encoding="cp1252")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise TerrorismDatasetError("The uploaded file is empty or is not a readable CSV.") from error

    columns = {str(column).strip().lower(): column for column in data.columns}
    text_column = next(
        (
            columns[name]
            for name in ("message", "text", "tweet", "headline")
            if name in columns
        ),
        None,
    )
    label_column = next(
        (
            columns[name]
            for name in ("label", "labels", "is_sarcastic")
            if name in columns
        ),
        None,
    )
    if text_column is None or label_column is None:
        raise TerrorismDatasetError(
            "The CSV must have a 'message', 'text', 'tweet', or 'headline' "
            "column and a 'label', 'labels', or 'is_sarcastic' column."
        )

    messages = data[text_column].fillna("").astype(str).str.strip()
    raw_labels = data[label_column].fillna("").astype(str).str.strip().str.lower()
    normalized_labels = raw_labels.str.replace(r"[\s-]+", "_", regex=True)
    label_aliases = (
        SARCASM_LABEL_ALIASES
        if str(label_column).strip().lower() == "is_sarcastic"
        else LABEL_ALIASES
    )
    labels = normalized_labels.map(label_aliases)
    if labels.isna().any():
        invalid = sorted(raw_labels[labels.isna()].unique())
        raise TerrorismDatasetError(
            "Labels must be sarcastic/not_sarcastic, terrorism/not_terrorism, "
            "pro_isis/anti_isis, or 0/1. "
            f"Unsupported label values: {', '.join(invalid[:5]) or '(blank)'}."
        )
    nonempty = messages.ne("")
    messages = messages[nonempty]
    labels = labels[nonempty]
    class_pair = set(labels.unique())
    supported_pairs = (
        {"terrorism", "not_terrorism"},
        {"pro_isis", "anti_isis"},
        {"sarcastic", "not_sarcastic"},
        {"0", "1"},
    )
    if len(messages) < 4:
        raise TerrorismDatasetError("At least four non-empty labeled messages are required.")
    class_counts = labels.value_counts()
    if class_pair not in supported_pairs:
        raise TerrorismDatasetError(
            "The dataset must contain both sarcastic and not_sarcastic, "
            "both terrorism and not_terrorism, both pro_isis and anti_isis, "
            "or both 0 and 1."
        )
    if class_counts.min() < 2:
        raise TerrorismDatasetError(
            "Each label needs at least two messages to create a training/testing split."
        )
    groups = None
    if "group" in columns:
        groups = data[columns["group"]].fillna("").astype(str).str.strip().str.lower()
        groups = groups[nonempty]
        if groups.eq("").any():
            raise TerrorismDatasetError(
                "Every non-empty message needs a group value when a 'group' column is provided."
            )
    return messages, labels, groups


def train_message_classifier(
    csv_source,
    model_path,
    test_size=0.2,
    neighbors=5,
    save_splits=True,
    evaluation_source=None,
    character_ngrams=False,
):
    messages, labels, groups = _read_dataset(csv_source)
    if evaluation_source is not None:
        x_train = messages
        y_train = labels
        x_test, y_test, _ = _read_dataset(evaluation_source)
        if set(y_test.unique()) != set(labels.unique()):
            raise TerrorismDatasetError(
                "The training and evaluation CSVs must contain the same two labels."
            )
    elif groups is None:
        try:
            train_indices, test_indices = train_test_split(
                np.arange(len(messages)),
                test_size=test_size,
                random_state=42,
                stratify=labels,
            )
        except ValueError as error:
            raise TerrorismDatasetError(
                "There are too few examples in one or both classes for the requested stratified train/test split."
            ) from error
    else:
        split_count = max(2, min(10, round(1 / test_size)))
        splitter = StratifiedGroupKFold(
            n_splits=split_count,
            shuffle=True,
            random_state=42,
        )
        try:
            candidates = list(splitter.split(messages, labels, groups))
        except ValueError as error:
            raise TerrorismDatasetError(
                "There are too few independent groups in one or both classes for a grouped train/test split."
            ) from error
        valid_candidates = [
            (train, test)
            for train, test in candidates
            if set(labels.iloc[train]) == set(labels.unique())
            and set(labels.iloc[test]) == set(labels.unique())
        ]
        if not valid_candidates:
            raise TerrorismDatasetError(
                "The grouped split could not keep both labels in training and testing data."
            )
        train_indices, test_indices = min(
            valid_candidates,
            key=lambda split: abs(len(split[1]) / len(messages) - test_size),
        )

    if evaluation_source is None:
        x_train = messages.iloc[train_indices]
        x_test = messages.iloc[test_indices]
        y_train = labels.iloc[train_indices]
        y_test = labels.iloc[test_indices]

    neighbor_count = min(neighbors, len(x_train))
    vectorizer_options = {
        "preprocessor": _normalize_message,
        "lowercase": True,
        "strip_accents": "unicode",
        "max_features": 200_000 if character_ngrams else 100_000,
        "sublinear_tf": True,
    }
    if character_ngrams:
        vectorizer_options.update(analyzer="char_wb", ngram_range=(3, 5))
    else:
        vectorizer_options["ngram_range"] = (1, 2)
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(**vectorizer_options),
            ),
            (
                "classifier",
                KNeighborsClassifier(
                    n_neighbors=neighbor_count,
                    weights="distance",
                    metric="cosine",
                    algorithm="brute",
                ),
            ),
        ]
    )
    try:
        model.fit(x_train, y_train)
        train_predictions = model.predict(x_train)
        test_predictions = model.predict(x_test)
    except ValueError as error:
        raise TerrorismDatasetError(
            f"The labeled messages could not train the classifier: {error}"
        ) from error

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    if save_splits:
        training = x_train.to_frame(name="message")
        training["label"] = y_train
        testing = x_test.to_frame(name="message")
        testing["label"] = y_test
        training.to_csv(model_path.parent / "training.csv", index=False)
        testing.to_csv(model_path.parent / "testing.csv", index=False)
    if "sarcastic" in labels.values:
        positive_label = "sarcastic"
        classification_mode = "sarcasm_binary"
    elif "terrorism" in labels.values:
        positive_label = "terrorism"
        classification_mode = "terrorism"
    elif "pro_isis" in labels.values:
        positive_label = "pro_isis"
        classification_mode = "isis_stance"
    else:
        positive_label = "1"
        classification_mode = "binary_01"
    train_metrics = _metrics(y_train, train_predictions, positive_label)
    test_metrics = _metrics(y_test, test_predictions, positive_label)
    _save_graph(
        model_path.parent / "knn_results.png",
        train_metrics,
        test_metrics,
        y_test,
        test_predictions,
    )
    return {
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "neighbors": neighbor_count,
        "total_rows": len(messages),
        "sampled": False,
        "feature_names": ["message"],
        "target_name": "label",
        "classification_mode": classification_mode,
    }


def train_sarcasm_classifier(dataset_path, model_path):
    try:
        data = pd.read_json(dataset_path, lines=True)
    except (OSError, ValueError) as error:
        raise TerrorismDatasetError(
            "The sarcasm dataset is not a readable newline-delimited JSON file."
        ) from error

    columns = {str(column).strip().lower(): column for column in data.columns}
    if "headline" not in columns or "is_sarcastic" not in columns:
        raise TerrorismDatasetError(
            "The sarcasm dataset must contain 'headline' and 'is_sarcastic' fields."
        )

    labels = pd.to_numeric(data[columns["is_sarcastic"]], errors="coerce")
    if labels.isna().any() or set(labels.unique()) != {0, 1}:
        raise TerrorismDatasetError(
            "The 'is_sarcastic' field must contain both numeric labels 0 and 1."
        )

    training_data = pd.DataFrame(
        {
            "message": data[columns["headline"]].fillna("").astype(str),
            "label": labels.map({0: "not_sarcastic", 1: "sarcastic"}),
        }
    )
    return train_message_classifier(
        StringIO(training_data.to_csv(index=False)),
        model_path,
    )


def predict_message(model_path, message):
    model = joblib.load(model_path)
    label = str(model.predict([message])[0])
    if label not in DISPLAY_LABELS:
        raise ValueError(f"The trained model has an unsupported label: {label}")
    class_probabilities = model.predict_proba([message])[0]
    class_index = list(model.classes_).index(label)
    return {
        "label": int(label) if label in {"0", "1"} else DISPLAY_LABELS[label],
        "confidence": round(float(class_probabilities[class_index]), 4),
    }
