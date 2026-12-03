"""NLP preprocessing and sentiment classification for movie reviews.

Expected CSV columns: review, sentiment (pos/neg or positive/negative).
"""
from __future__ import annotations
import argparse
import re
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

def preprocess_text(text: str) -> str:
    """Normalize a review while retaining words and useful word boundaries."""
    text = str(text).lower()
    text = re.sub(r"https?://\\S+|www\\.\\S+", " ", text)
    text = re.sub(r"[^a-z\\s]", " ", text)
    return re.sub(r"\\s+", " ", text).strip()

def load_dataset(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}. Add a CSV with 'review' and 'sentiment' columns.")
    df = pd.read_csv(path)
    missing = {"review", "sentiment"}.difference(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
    df = df.dropna(subset=["review", "sentiment"]).copy()
    labels = df["sentiment"].astype(str).str.strip().str.lower()
    y = labels.map({"pos": 1, "positive": 1, "neg": 0, "negative": 0})
    valid = y.notna() & df["review"].astype(str).str.strip().ne("")
    if valid.sum() < 10:
        raise ValueError("At least 10 valid labeled reviews are required.")
    X = df.loc[valid, "review"].astype(str).map(preprocess_text)
    y = y.loc[valid].astype(int)
    if y.nunique() != 2:
        raise ValueError("The dataset must contain both positive and negative labels.")
    return X, y

def main():
    parser = argparse.ArgumentParser(description="Train and compare movie-review sentiment models.")
    parser.add_argument("--data", type=Path, default=Path("movie_reviews.csv"))
    parser.add_argument("--max-features", type=int, default=5000)
    parser.add_argument("--cv", type=int, default=3)
    args = parser.parse_args()
    if args.max_features < 1 or args.cv < 2:
        parser.error("--max-features must be positive and --cv must be at least 2.")
    X, y = load_dataset(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    candidates = {
        "Logistic Regression": (LogisticRegression(max_iter=3000), {"classifier__C": [0.1, 1.0, 10.0]}),
        "Naive Bayes": (MultinomialNB(), {"classifier__alpha": [0.1, 0.5, 1.0]}),
        "Linear SVM": (LinearSVC(), {"classifier__C": [0.1, 1.0, 10.0]}),
    }
    results, best_estimators = [], {}
    for name, (classifier, grid) in candidates.items():
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=args.max_features, stop_words="english")),
            ("classifier", classifier),
        ])
        search = GridSearchCV(pipeline, grid, cv=args.cv, scoring="f1", n_jobs=-1, refit=True)
        print(f"\\nTuning {name}...")
        search.fit(X_train, y_train)
        predictions = search.predict(X_test)
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1 Score": f1_score(y_test, predictions, zero_division=0),
        })
        best_estimators[name] = search.best_estimator_
        print(f"Best parameters: {search.best_params_}")
        print(classification_report(y_test, predictions, target_names=["Negative", "Positive"], zero_division=0))
    comparison = pd.DataFrame(results).sort_values("F1 Score", ascending=False)
    print("\\nModel comparison:")
    print(comparison.to_string(index=False))
    best_name = comparison.iloc[0]["Model"]
    best_predictions = best_estimators[best_name].predict(X_test)
    ConfusionMatrixDisplay(confusion_matrix(y_test, best_predictions),
        display_labels=["Negative", "Positive"]).plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.show()
    comparison.set_index("Model")[["Accuracy", "Precision", "Recall", "F1 Score"]].plot(
        kind="bar", ylim=(0, 1), rot=0, figsize=(10, 6))
    plt.ylabel("Score")
    plt.title("Sentiment Model Comparison")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
