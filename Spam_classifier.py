"""Train a spam classifier on the UCI SMS Spam Collection dataset."""
import io
import urllib.request
import zipfile
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DATA_PATH = Path("data/SMSSpamCollection")
MODEL_PATH = Path("model.joblib")


def download_data():
    """Download and unzip the dataset if it isn't on disk yet."""
    if DATA_PATH.exists():
        return
    print("Downloading dataset...")
    DATA_PATH.parent.mkdir(exist_ok=True)
    with urllib.request.urlopen(URL) as resp:
        with zipfile.ZipFile(io.BytesIO(resp.read())) as z:
            z.extract("SMSSpamCollection", DATA_PATH.parent)


def load_data():
    download_data()
    df = pd.read_csv(DATA_PATH, sep="\t", names=["label", "message"])
    df["label"] = (df["label"] == "spam").astype(int)  # 1 = spam, 0 = ham
    return df


def make_pipeline(model):
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english",
                                  ngram_range=(1, 2), min_df=2)),
        ("clf", model),
    ])


def main():
    df = load_data()
    print(f"Loaded {len(df)} messages ({df['label'].sum()} spam)\n")

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label"], test_size=0.2, random_state=42,
        stratify=df["label"],
    )

    candidates = {
        "Naive Bayes": make_pipeline(MultinomialNB()),
        "Logistic Regression": make_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced")),
    }

    best_name, best_model, best_acc = None, None, 0.0
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"=== {name} ===")
        print(f"Accuracy: {acc:.4f}")
        print("Confusion matrix [[TN FP], [FN TP]]:")
        print(confusion_matrix(y_test, preds))
        print(classification_report(y_test, preds, target_names=["ham", "spam"]))
        if acc > best_acc:
            best_name, best_model, best_acc = name, pipe, acc

    joblib.dump(best_model, MODEL_PATH)
    print(f"Saved best model ({best_name}, {best_acc:.4f}) to {MODEL_PATH}")


if __name__ == "__main__":
    main()
