
import argparse
import os
import re
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data/raw/tickets.csv"
MODEL_DIR = ROOT / "models"

BASE_DRIVE = "/content/drive/MyDrive/TicketRouter-FDE"
MLFLOW_DB = f"{BASE_DRIVE}/mlflow/mlflow.db"
MLFLOW_ARTIFACTS = f"{BASE_DRIVE}/mlflow/artifacts"
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{MLFLOW_DB}")

RF_EXPERIMENT = "ticket-router-randomforest"
CMP_EXPERIMENT = "ticket-router-comparison"

TFIDF_PARAMS = {"max_features": 5000, "ngram_range": (1, 2), "sublinear_tf": True}
LR_PARAMS = {"C": 1.0, "max_iter": 1000, "random_state": 42}
RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": None,
    "min_samples_split": 2,
    "random_state": 42,
    "n_jobs": -1,
}


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_split():
    df = pd.read_csv(RAW_DATA)
    df["text"] = (df["subject"].fillna("") + " " + df["description"].fillna("")).apply(clean_text)
    df["group"] = df["subject"].fillna("").str.strip().str.lower()
    df = (
        df[["ticket_id", "text", "queue", "group"]]
        .dropna()
        .drop_duplicates(subset=["ticket_id"])
        .reset_index(drop=True)
    )

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(splitter.split(df, df["queue"], groups=df["group"]))
    return (
        df.iloc[train_idx]["text"], df.iloc[train_idx]["queue"],
        df.iloc[test_idx]["text"], df.iloc[test_idx]["queue"],
    )


def train_and_eval(X_train, y_train, X_test, y_test, estimator):
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("classifier", estimator),
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision_weighted": precision_score(y_test, preds, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_test, preds, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_test, preds, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_test, preds, average="macro", zero_division=0),
    }
    return pipe, metrics


def log_run(experiment_name, run_name, pipe, estimator, model_params, metrics, n_train, n_test):
    mlflow.set_experiment(experiment_name)
    trusted = ["sklearn.tree._tree.Tree"] if isinstance(estimator, RandomForestClassifier) else None
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "algorithm": estimator.__class__.__name__,
            "split_strategy": "stratified_group_kfold",
            "train_rows": n_train,
            "test_rows": n_test,
            **{f"tfidf_{k}": str(v) for k, v in TFIDF_PARAMS.items()},
            **{f"model_{k}": v for k, v in model_params.items() if k != "n_jobs"},
        })
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(sk_model=pipe, name=run_name, skops_trusted_types=trusted)
    print(f"[{experiment_name}] {run_name} | acc={metrics['accuracy']:.4f} | f1_macro={metrics['f1_macro']:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Export local model and CSV without logging new MLflow runs.",
    )
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = load_split()
    lr_est = LogisticRegression(**LR_PARAMS)
    rf_est = RandomForestClassifier(**RF_PARAMS)

    lr_pipe, lr_metrics = train_and_eval(X_train, y_train, X_test, y_test, lr_est)
    rf_pipe, rf_metrics = train_and_eval(X_train, y_train, X_test, y_test, rf_est)

    if not args.export_only:
        Path(MLFLOW_ARTIFACTS).mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(TRACKING_URI)
        for exp in (RF_EXPERIMENT, CMP_EXPERIMENT):
            if mlflow.get_experiment_by_name(exp) is None:
                mlflow.create_experiment(exp, artifact_location=f"file://{MLFLOW_ARTIFACTS}")

        log_run(RF_EXPERIMENT, "random-forest", rf_pipe, rf_est, RF_PARAMS, rf_metrics, len(X_train), len(X_test))
        log_run(CMP_EXPERIMENT, "logistic-regression-baseline", lr_pipe, lr_est, LR_PARAMS, lr_metrics, len(X_train), len(X_test))
        log_run(CMP_EXPERIMENT, "random-forest", rf_pipe, rf_est, RF_PARAMS, rf_metrics, len(X_train), len(X_test))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    rf_path = MODEL_DIR / "random_forest_model.pkl"
    cmp_path = MODEL_DIR / "comparison_results.csv"

    joblib.dump(rf_pipe, rf_path)
    comparison = pd.DataFrame([
        {
            "model": "logistic-regression-baseline",
            "algorithm": "LogisticRegression",
            "split_strategy": "stratified_group_kfold",
            **lr_metrics,
        },
        {
            "model": "random-forest",
            "algorithm": "RandomForestClassifier",
            "split_strategy": "stratified_group_kfold",
            **rf_metrics,
        },
    ]).sort_values(by="f1_macro", ascending=False)
    comparison.to_csv(cmp_path, index=False)

    print(f"Saved model: {rf_path}")
    print(f"Saved comparison: {cmp_path}")
    print("\n" + comparison.to_string(index=False))


if __name__ == "__main__":
    main()
