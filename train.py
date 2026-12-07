"""
Train and compare 3 phishing-email classifiers (TF-IDF features).

Usage:
    python train.py --data data/phishing_email.csv

It prints a comparison table, saves results/metrics.csv, a confusion-matrix
image, and the final (explainable) Logistic Regression pipeline to
models/phishing_model.joblib.

THE NUMBERS FOR YOUR RESUME COME FROM results/metrics.csv - copy them exactly.
"""
import argparse
import os
import re

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, ConfusionMatrixDisplay, f1_score,
                             precision_score, recall_score, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# Column names used by the common Kaggle phishing datasets
TEXT_COLS = ["text_combined", "Email Text", "text", "body", "email", "content", "message"]
LABEL_COLS = ["label", "Email Type", "class", "is_phishing", "type"]


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " url ", text)     # all links -> "url"
    text = re.sub(r"\S+@\S+", " emailaddr ", text)              # email ids -> token
    text = re.sub(r"\d+", " num ", text)                        # numbers -> token
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def to_binary(label) -> int:
    """1 = phishing, 0 = safe. Handles 0/1 and text labels."""
    s = str(label).strip().lower()
    if s in {"1", "phishing", "phishing email", "spam", "true"}:
        return 1
    if s in {"0", "safe", "safe email", "legitimate", "ham", "false"}:
        return 0
    raise ValueError(f"Unknown label value: {label}")


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding_errors="ignore")
    text_col = next((c for c in TEXT_COLS if c in df.columns), None)
    label_col = next((c for c in LABEL_COLS if c in df.columns), None)
    if text_col is None or label_col is None:
        raise SystemExit(f"Could not find text/label columns. Columns are: {list(df.columns)}\n"
                         "Edit TEXT_COLS / LABEL_COLS at the top of train.py.")
    df = df[[text_col, label_col]].dropna()
    df.columns = ["text", "label"]
    df["label"] = df["label"].map(to_binary)
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0].drop_duplicates("text")
    return df


def make_pipeline(clf) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=50000,
                                  min_df=2, stop_words="english", sublinear_tf=True)),
        ("clf", clf),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()

    df = load_data(args.data)
    print(f"Loaded {len(df)} emails | phishing: {df.label.sum()} | safe: {(df.label == 0).sum()}")

    X_train, X_test, y_train, y_test = train_test_split(
        df.text, df.label, test_size=0.2, random_state=42, stratify=df.label)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=5),
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Linear SVM": LinearSVC(C=1),
    }

    rows, fitted = [], {}
    for name, clf in models.items():
        pipe = make_pipeline(clf).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({
            "model": name,
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred), 4),
            "recall": round(recall_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred), 4),
        })
        fitted[name] = (pipe, pred)
        print(f"\n=== {name} ===\n{classification_report(y_test, pred, target_names=['safe', 'phishing'])}")

    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    metrics = pd.DataFrame(rows)
    metrics["n_emails_total"] = len(df)
    metrics["n_test"] = len(y_test)
    metrics.to_csv("results/metrics.csv", index=False)
    print("\n", metrics.to_string(index=False))

    # We deploy Logistic Regression: it is accurate AND explainable (word weights)
    best_pipe, best_pred = fitted["Logistic Regression"]
    ConfusionMatrixDisplay.from_predictions(y_test, best_pred, display_labels=["safe", "phishing"])
    plt.title("Logistic Regression - confusion matrix")
    plt.savefig("results/confusion_matrix.png", dpi=150, bbox_inches="tight")

    ax = metrics.set_index("model")[["accuracy", "precision", "recall", "f1"]].plot.bar(figsize=(8, 4))
    ax.set_ylim(0.8, 1.0); ax.set_title("Model comparison"); plt.xticks(rotation=0)
    plt.savefig("results/model_comparison.png", dpi=150, bbox_inches="tight")

    # stop_words_ keeps every word that was dropped (can be 100s of MB) - not needed for predictions
    best_pipe.named_steps["tfidf"].stop_words_ = None
    joblib.dump(best_pipe, "models/phishing_model.joblib", compress=3)
    print(f"Model size: {os.path.getsize('models/phishing_model.joblib') / 1e6:.1f} MB")
    print("\nSaved models/phishing_model.joblib and results/ (metrics.csv, PNGs)")


if __name__ == "__main__":
    main()
