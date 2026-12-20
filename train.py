import argparse
import pickle
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


FEATURE_COLUMNS = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course",
]
TARGET_SCORE_COLUMNS = ["math score", "reading score", "writing score"]


def load_data(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = set(FEATURE_COLUMNS + TARGET_SCORE_COLUMNS)
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = data.drop_duplicates()
    data = data.dropna(subset=FEATURE_COLUMNS)
    data = data.dropna(subset=TARGET_SCORE_COLUMNS)

    for column in TARGET_SCORE_COLUMNS:
        data = data[(data[column] >= 0) & (data[column] <= 100)]

    data["average_score"] = data[TARGET_SCORE_COLUMNS].mean(axis=1)
    data["at_risk"] = (data["average_score"] < 60).astype(int)
    return data


def build_pipeline(classifier):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                FEATURE_COLUMNS,
            )
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def tune_and_select(X_train, y_train):
    searches = {
        "logistic_regression": (
            build_pipeline(
                LogisticRegression(max_iter=1000, solver="liblinear", random_state=42)
            ),
            {
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
        "random_forest": (
            build_pipeline(
                RandomForestClassifier(random_state=42, n_jobs=-1)
            ),
            {
                "classifier__n_estimators": [100, 250],
                "classifier__max_depth": [4, 8, None],
                "classifier__min_samples_leaf": [1, 3],
            },
        ),
        "gradient_boosting": (
            build_pipeline(
                GradientBoostingClassifier(random_state=42)
            ),
            {
                "classifier__n_estimators": [50, 100],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [1, 2],
            },
        ),
    }

    fitted = {}
    for name, (pipeline, params) in searches.items():
        search = GridSearchCV(
            pipeline,
            params,
            cv=5,
            scoring="roc_auc",
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        fitted[name] = search
        print(
            f"{name}: ROC-AUC={search.best_score_:.4f} "
            f"params={search.best_params_}"
        )

    best_name = max(fitted, key=lambda name: fitted[name].best_score_)
    return fitted[best_name].best_estimator_, best_name, fitted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="StudentsPerformance.csv")
    parser.add_argument("--output", default="model.bin")
    args = parser.parse_args()

    data = load_data(args.data)
    X = data[FEATURE_COLUMNS]
    y = data["at_risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model, best_name, _ = tune_and_select(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print(f"\nSelected model: {best_name}")
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"Test F1: {f1_score(y_test, predictions):.4f}")
    print(f"Test ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}")
    print(classification_report(y_test, predictions, target_names=["not at risk", "at risk"]))

    artifact = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "target": "at_risk",
        "model_name": best_name,
    }
    output_path = Path(args.output)
    with output_path.open("wb") as output_file:
        pickle.dump(artifact, output_file)
    print(f"Saved model artifact to {output_path}")


if __name__ == "__main__":
    main()
