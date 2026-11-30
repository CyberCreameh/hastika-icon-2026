"""Fit the selected word12_char25 classifier and write ID-keyed test labels."""
import argparse
import html
import re

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

LABELS = ["Gender", "Political", "Religion", "Geo-political", "Violence", "Others"]


def normalize_text(text):
    text = html.unescape(str(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"@\w+", " USER ", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    return re.sub(r"\s+", " ", text).strip()


def predict(train_text, train_labels, test_text):
    word = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode",
        token_pattern=r"(?u)\b\w+\b", dtype=np.float32,
    )
    char = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True, dtype=np.float32,
    )
    train_text = [normalize_text(value) for value in train_text]
    test_text = [normalize_text(value) for value in test_text]
    train_features = normalize(hstack(
        [word.fit_transform(train_text), 2.0 * char.fit_transform(train_text)], format="csr",
    ))
    test_features = normalize(hstack(
        [word.transform(test_text), 2.0 * char.transform(test_text)], format="csr",
    ))
    model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=600)
    model.fit(train_features, train_labels)
    order = np.argsort([LABELS.index(label) for label in model.classes_])
    indices = model.predict_log_proba(test_features)[:, order].argmax(axis=1)
    return [LABELS[i] for i in indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    train = pd.read_csv(args.train, usecols=["Comment", "Hate Category"], keep_default_na=False)
    test = pd.read_csv(args.test, dtype={"id": str}, usecols=["id", "Comment"], keep_default_na=False)
    if test["id"].isna().any() or not test["id"].is_unique:
        parser.error("Test IDs must be present and unique.")
    if set(train["Hate Category"]) != set(LABELS):
        parser.error("Training labels must contain the six HASTIKA target categories.")
    labels = predict(train["Comment"], train["Hate Category"], test["Comment"])
    pd.DataFrame({"id": test["id"], "label": labels}).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
