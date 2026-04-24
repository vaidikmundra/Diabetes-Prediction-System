from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


@dataclass
class ModelResult:
    name: str
    accuracy: float
    precision: float
    recall: float


def load_data(data_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(data_path)
    if "Outcome" not in frame.columns:
        raise ValueError(
            "CSV must contain an 'Outcome' column as target (0/1)."
        )
    x = frame.drop(columns=["Outcome"])
    y = frame["Outcome"].astype(int)
    return x, y


def build_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = x.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [
        col for col in x.columns if col not in numeric_cols
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )
    return preprocessor


def train_and_evaluate(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Tuple[Dict[str, ModelResult], Pipeline]:
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1200),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
        ),
    }

    preprocessor = build_preprocessor(x_train)
    results: Dict[str, ModelResult] = {}
    fitted_models: Dict[str, Pipeline] = {}

    for name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("selector", SelectKBest(score_func=f_classif, k=8)),
                ("model", model),
            ]
        )
        pipeline.fit(x_train, y_train)
        y_pred = pipeline.predict(x_test)
        fitted_models[name] = pipeline

        results[name] = ModelResult(
            name=name,
            accuracy=accuracy_score(y_test, y_pred),
            precision=precision_score(y_test, y_pred, zero_division=0),
            recall=recall_score(y_test, y_pred, zero_division=0),
        )

    best_name = max(results, key=lambda key: results[key].accuracy)
    return results, fitted_models[best_name]


def print_results(results: Dict[str, ModelResult]) -> None:
    print("\nModel Evaluation Results")
    print("-" * 60)
    print(f"{'Model':<22}{'Accuracy':<12}{'Precision':<12}{'Recall':<12}")
    print("-" * 60)
    for result in results.values():
        print(
            f"{result.name:<22}"
            f"{result.accuracy:<12.3f}"
            f"{result.precision:<12.3f}"
            f"{result.recall:<12.3f}"
        )
    print("-" * 60)

    best = max(results.values(), key=lambda x: x.accuracy)
    print(
        f"Best model: {best.name} | "
        f"Accuracy: {best.accuracy * 100:.2f}%"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diabetes prediction classification pipeline."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/diabetes_dataset.csv",
        help=(
            "CSV path. Must include health features and "
            "'Outcome' column as target."
        ),
    )
    parser.add_argument(
        "--model-output",
        type=str,
        default="models/diabetes_model.joblib",
        help="Output path to save trained best model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    x, y = load_data(args.data)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    results, best_pipeline = train_and_evaluate(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
    )
    print_results(results)

    model_path = Path(args.model_output)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)
    print(f"Saved best model to: {model_path}")


if __name__ == "__main__":
    main()
