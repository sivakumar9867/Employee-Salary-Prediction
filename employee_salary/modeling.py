"""Data validation, preprocessing, model construction, and evaluation."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

CLASS_LABELS = ("<=50K", ">50K")
POSITIVE_LABEL = ">50K"
NUMERICAL_FEATURES = (
    "age",
    "fnlwgt",
    "educational-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
)
CATEGORICAL_FEATURES = (
    "workclass",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "gender",
    "native-country",
)
REQUIRED_COLUMNS = (
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "educational-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "gender",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
)
HISTORICAL_BASELINE_ACCURACY = {
    "K-Nearest Neighbors": 0.8269,
    "Logistic Regression": 0.8273,
    "Multi-Layer Perceptron": 0.8518,
}


def validate_dataset(data: pd.DataFrame) -> None:
    """Raise ValueError when required columns or binary income labels are invalid."""
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    if data["income"].isna().any():
        raise ValueError("Target column 'income' must not contain missing values.")

    observed_labels = set(data["income"].unique())
    invalid_labels = observed_labels - set(CLASS_LABELS)
    if invalid_labels:
        raise ValueError(f"Target column 'income' has unsupported labels: {sorted(invalid_labels)}")
    if observed_labels != set(CLASS_LABELS):
        raise ValueError(
            "Target column 'income' must contain both classes: "
            f"{list(CLASS_LABELS)}."
        )


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset and validate its schema and target labels."""
    data = pd.read_csv(path)
    validate_dataset(data)
    return data


def _replace_unknown_categories(values: Any) -> Any:
    """Treat Adult dataset question marks and empty strings as missing values."""
    if isinstance(values, pd.DataFrame):
        return values.replace(["?", ""], np.nan)
    array = np.asarray(values, dtype=object).copy()
    array[(array == "?") | (array == "")] = np.nan
    return array


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing steps that are fitted only within each model pipeline."""
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            (
                "unknown_to_missing",
                FunctionTransformer(
                    _replace_unknown_categories,
                    feature_names_out="one-to-one",
                ),
            ),
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, list(NUMERICAL_FEATURES)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def build_model_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Build fresh preprocessing/model pipelines for the three original algorithms."""
    estimators = {
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "Multi-Layer Perceptron": MLPClassifier(
            solver="adam",
            hidden_layer_sizes=(5, 2),
            random_state=random_state,
            max_iter=1000,
        ),
    }
    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        for name, estimator in estimators.items()
    }


def split_dataset(
    data: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Validate, prepare features, and create a reproducible stratified split."""
    validate_dataset(data)
    features = data.drop(columns=["income", "education"])
    target = data["income"]
    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )


def _positive_class_scores(model: Pipeline, features: pd.DataFrame) -> np.ndarray | None:
    """Return scores oriented toward >50K when the estimator supports ROC-AUC."""
    classifier = model.named_steps["classifier"]
    classes = list(classifier.classes_)
    positive_index = classes.index(POSITIVE_LABEL)

    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, positive_index]
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(features))
        if scores.ndim == 1:
            return scores if positive_index == 1 else -scores
        return scores[:, positive_index]
    return None


def evaluate_models(
    models: dict[str, Pipeline],
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, dict[str, Any]]:
    """Fit each pipeline and return consistent classification metrics and reports."""
    results = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        scores = _positive_class_scores(model, x_test)
        results[name] = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(
                precision_score(y_test, predictions, pos_label=POSITIVE_LABEL, zero_division=0)
            ),
            "recall": float(
                recall_score(y_test, predictions, pos_label=POSITIVE_LABEL, zero_division=0)
            ),
            "f1_score": float(
                f1_score(y_test, predictions, pos_label=POSITIVE_LABEL, zero_division=0)
            ),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
            "confusion_matrix": confusion_matrix(
                y_test,
                predictions,
                labels=CLASS_LABELS,
            ).tolist(),
            "classification_report": classification_report(
                y_test,
                predictions,
                labels=CLASS_LABELS,
                target_names=CLASS_LABELS,
                output_dict=True,
                zero_division=0,
            ),
            "roc_auc": (
                float(roc_auc_score(y_test, scores))
                if scores is not None
                else None
            ),
        }
    return results
