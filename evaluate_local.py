"""Score trusted local DVC outputs without connecting to MLflow."""

import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score


def evaluate(root):
    train = pd.read_csv(root / "data/interim/train_processed.csv", usecols=["category"])
    test = pd.read_csv(root / "data/interim/test_processed.csv",
                       usecols=["category", "clean_comment"])
    labels = [-1, 0, 1]
    for frame in (train, test):
        if frame.empty or not frame["category"].isin(labels).all():
            raise ValueError("Expected nonempty splits with labels -1, 0 and 1")

    with (root / "tfidf_vectorizer.pkl").open("rb") as stream:
        vectorizer = pickle.load(stream)
    with (root / "lgbm_model.pkl").open("rb") as stream:
        model = pickle.load(stream)
    features = vectorizer.transform(test["clean_comment"].fillna(""))
    predictions = model.predict(features)
    majority = train["category"].mode().iloc[0]

    def score(values):
        return float(f1_score(test["category"], values, average="macro",
                              labels=labels, zero_division=0))

    return {
        "test_rows": len(test),
        "macro_f1": score(predictions),
        "majority_macro_f1": score([majority] * len(test)),
        "class_counts": {str(k): int((test["category"] == k).sum()) for k in labels},
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(__file__).resolve().parent), indent=2))
