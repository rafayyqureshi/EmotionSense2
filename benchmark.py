"""Fit on training data, select on validation, evaluate the exported model."""
import hashlib
import json
import re
from urllib.request import urlopen
from io import BytesIO
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from classify import ROOT, load, predict

REV = "cab853a1dbdf4c42c2b3ef2173804746df8825fe"
LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
HASHES = {
    "train": "10817f0f2ea42358bc62f69a09dfb8bd71701727df6d5a387bea742f3ea06417",
    "validation": "c70f0e660b5ebd1ea9a37d2a851f516f08a6d6477cdfc11be204e22a2f1102fd",
    "test": "6f8407fa1ca9c310f55781f082ed73812f6551e8dda2c61973123a121869245b",
}


def read_split(name, seen):
    path = Path(name + ".parquet")
    url = f"https://huggingface.co/datasets/dair-ai/emotion/resolve/{REV}/split/{name}-00000-of-00001.parquet"
    data = path.read_bytes() if path.exists() else urlopen(url, timeout=90).read()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected {name} data")
    frame = pd.read_parquet(BytesIO(data))
    frame["key"] = frame.text.map(lambda s: " ".join(re.findall("[a-z]+", s.lower())))
    frame = frame.drop_duplicates("key")
    frame = frame.loc[~frame.key.isin(seen)]
    seen.update(frame.key)
    return frame


def metrics(y, pred):
    return dict(accuracy=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"))


def main():
    seen = set()
    train, valid = (read_split(n, seen) for n in ["train", "validation"])
    vec = TfidfVectorizer(token_pattern="[a-z]+", max_features=5000)
    x = vec.fit_transform(train.text)
    v = vec.transform(valid.text)
    trials = {}
    models = {}
    for c in (1, 10, 50):
        model = LogisticRegression(C=c, max_iter=500, class_weight="balanced", tol=1e-6)
        model.fit(x, train.label)
        trials[c] = metrics(valid.label, model.predict(v))
        models[c] = model
    best = max(trials, key=lambda c: trials[c]["macro_f1"])
    fit = models[best]
    weights = np.column_stack([vec.idf_, fit.coef_.T]).round(6)
    export = dict(labels=LABELS, bias=fit.intercept_.round(6).tolist(),
                  words=dict(zip(vec.get_feature_names_out(), weights.tolist())))
    (ROOT / "classifier.json").write_text(json.dumps(export, separators=(",", ":")))
    test = read_split("test", seen)
    artifact = load()
    scores = [predict(s, artifact) for s in test.text]
    y = test.label.to_numpy()
    preds = np.array([np.argmax(list(s.values())) if s else -1 for s in scores])
    covered = preds >= 0
    np.testing.assert_array_equal(preds[covered], fit.predict(vec.transform(test.text))[covered])
    assert covered.all(), "Review abstentions before publishing metrics"
    report = dict(source_revision=REV, train=len(train), validation=len(valid), test=len(test),
                  validation_trials=trials, selected_C=best, labels=LABELS,
                  baseline=metrics(y, np.full_like(y, train.label.mode()[0])),
                  test_metrics=metrics(y, preds), confusion=confusion_matrix(y, preds).tolist(),
                  breakdown=classification_report(y, preds, target_names=LABELS, output_dict=True))
    (ROOT / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report["test_metrics"])


if __name__ == "__main__":
    main()
