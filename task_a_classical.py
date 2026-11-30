"""Replay the four classical estimators defined by notebook cell 586."""
import html
import re

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def clean(s):
    s = html.unescape(str(s))
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def model_scores(train, test):
    tr = train.Comment.fillna("").astype(str).map(clean).tolist()
    te = test.Comment.fillna("").astype(str).map(clean).tolist()
    y = train.Label.map({"Non-Hate": 0, "Hate": 1}).to_numpy()
    tfidf_common = {"min_df": 2, "sublinear_tf": True}
    cw = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                         max_features=100000, **tfidf_common)
    ww = TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                         max_features=50000, **tfidf_common)
    x = hstack([cw.fit_transform(tr), 0.5 * ww.fit_transform(tr)], format="csr")
    x_te = hstack([cw.transform(te), 0.5 * ww.transform(te)], format="csr")
    clf = LogisticRegression(C=2.0, max_iter=2000, random_state=42).fit(x, y)
    w050 = clf.predict_proba(x_te)[:, 1]
    del x, x_te
    count_common = {"min_df": 2, "binary": True, "lowercase": True, "dtype": np.float32}
    cvw = CountVectorizer(analyzer="word", ngram_range=(1, 2),
                          max_features=50000, **count_common)
    cvc = CountVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                          max_features=100000, **count_common)
    xw, xc = cvw.fit_transform(tr), cvc.fit_transform(tr)
    xw_te, xc_te = cvw.transform(te), cvc.transform(te)

    def nb_probs(x, x_te):
        pos = np.asarray(x[y == 1].sum(axis=0)).ravel()
        neg = np.asarray(x[y == 0].sum(axis=0)).ravel()
        ratio = np.log(((1. + pos) / (1. + (y == 1).sum())) /
                       ((1. + neg) / (1. + (y == 0).sum()))).astype(np.float32)
        model = LogisticRegression(C=1., solver="liblinear", max_iter=3000, random_state=42)
        model.fit(x.multiply(ratio).tocsr(), y)
        return model.predict_proba(x_te.multiply(ratio).tocsr())[:, 1]

    word = nb_probs(xw, xw_te)
    char = nb_probs(xc, xc_te)
    both = nb_probs(hstack([xw, xc], format="csr"), hstack([xw_te, xc_te], format="csr"))
    return np.column_stack([w050, both, char, word])
