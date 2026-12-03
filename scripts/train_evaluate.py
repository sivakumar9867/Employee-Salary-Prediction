"""Train the project classifiers and print their test-set evaluation."""

import argparse
import json
from pathlib import Path

from employee_salary import build_model_pipelines, evaluate_models, load_dataset, split_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "adult.csv",
        help="Path to the Adult income CSV (default: repository-root adult.csv).",
    )
    args = parser.parse_args()

    data = load_dataset(args.data)
    x_train, x_test, y_train, y_test = split_dataset(data)
    results = evaluate_models(
        build_model_pipelines(),
        x_train,
        x_test,
        y_train,
        y_test,
    )
    print(
        json.dumps(
            {
                "dataset": {
                    "rows": len(data),
                    "train_rows": len(x_train),
                    "test_rows": len(x_test),
                    "target": "income",
                    "class_labels": ["<=50K", ">50K"],
                },
                "positive_class": ">50K",
                "metrics": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
