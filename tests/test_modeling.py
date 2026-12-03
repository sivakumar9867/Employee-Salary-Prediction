import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from employee_salary import (
    CLASS_LABELS,
    build_model_pipelines,
    build_preprocessor,
    evaluate_models,
    split_dataset,
    validate_dataset,
)
from employee_salary.modeling import CATEGORICAL_FEATURES, NUMERICAL_FEATURES


def make_dataset(rows: int = 40) -> pd.DataFrame:
    """Create a small balanced fixture matching the Adult dataset schema."""
    index = np.arange(rows)
    labels = np.where(index % 2, ">50K", "<=50K")
    data = pd.DataFrame(
        {
            "age": 20 + index,
            "workclass": np.where(index % 5 == 0, "?", "Private"),
            "fnlwgt": 100_000 + index * 100,
            "education": np.where(index % 3 == 0, "Bachelors", "HS-grad"),
            "educational-num": 9 + index % 5,
            "marital-status": np.where(index % 2, "Married", "Never-married"),
            "occupation": np.where(index % 4 == 0, "?", "Sales"),
            "relationship": np.where(index % 2, "Husband", "Not-in-family"),
            "race": np.where(index % 3, "White", "Black"),
            "gender": np.where(index % 2, "Male", "Female"),
            "capital-gain": index * 10,
            "capital-loss": index % 7,
            "hours-per-week": 30 + index % 20,
            "native-country": np.where(index % 6 == 0, "?", "United-States"),
            "income": labels,
        }
    )
    data.loc[2, "age"] = np.nan
    return data


def test_dataset_schema_and_target_validation() -> None:
    data = make_dataset()
    validate_dataset(data)

    with pytest.raises(ValueError, match="missing required columns"):
        validate_dataset(data.drop(columns=["educational-num"]))

    invalid_target = data.copy()
    invalid_target.loc[0, "income"] = "unknown"
    with pytest.raises(ValueError, match="unsupported labels"):
        validate_dataset(invalid_target)

    one_class = data.assign(income="<=50K")
    with pytest.raises(ValueError, match="both classes"):
        validate_dataset(one_class)


def test_preprocessor_and_model_construction() -> None:
    preprocessor = build_preprocessor()
    assert set(preprocessor.transformers[0][2]) == set(NUMERICAL_FEATURES)
    assert set(preprocessor.transformers[1][2]) == set(CATEGORICAL_FEATURES)
    categorical_pipeline = preprocessor.transformers[1][1]
    encoder = categorical_pipeline.named_steps["onehot"]
    assert isinstance(encoder, OneHotEncoder)
    assert encoder.handle_unknown == "ignore"

    models = build_model_pipelines()
    assert set(models) == {
        "K-Nearest Neighbors",
        "Logistic Regression",
        "Multi-Layer Perceptron",
    }
    assert all(isinstance(model, Pipeline) for model in models.values())


def test_unknown_categories_and_unseen_test_records_are_supported() -> None:
    data = make_dataset()
    x_train, x_test, y_train, _ = split_dataset(data)
    model = build_model_pipelines()["Logistic Regression"]
    model.fit(x_train, y_train)

    unseen_record = x_test.iloc[[0]].copy()
    unseen_record.loc[:, "workclass"] = "New-workclass"
    unseen_record.loc[:, "occupation"] = "New-occupation"
    predictions = model.predict(unseen_record)
    assert len(predictions) == 1
    assert predictions[0] in CLASS_LABELS


def test_split_is_reproducible_and_stratified() -> None:
    data = make_dataset()
    first = split_dataset(data)
    second = split_dataset(data)
    for first_part, second_part in zip(first, second):
        assert first_part.equals(second_part)
    assert first[2].value_counts(normalize=True).to_dict() == first[3].value_counts(
        normalize=True
    ).to_dict()


def test_evaluation_returns_valid_metrics_and_reports() -> None:
    data = make_dataset()
    x_train, x_test, y_train, y_test = split_dataset(data)
    results = evaluate_models(
        {"Logistic Regression": build_model_pipelines()["Logistic Regression"]},
        x_train,
        x_test,
        y_train,
        y_test,
    )
    metrics = results["Logistic Regression"]
    assert {
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "balanced_accuracy",
        "confusion_matrix",
        "classification_report",
        "roc_auc",
    } <= metrics.keys()
    for key in ("accuracy", "precision", "recall", "f1_score", "balanced_accuracy", "roc_auc"):
        assert 0.0 <= metrics[key] <= 1.0
    assert np.asarray(metrics["confusion_matrix"]).shape == (2, 2)
    assert set(metrics["classification_report"]) >= {"<=50K", ">50K", "accuracy"}
