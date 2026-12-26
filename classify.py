"""Portable inference for the fitted TF-IDF model, no model downloads."""
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load():
    return json.loads((ROOT / "classifier.json").read_text())


def predict(text, model):
    vocab = model["words"]
    counts = Counter(re.findall("[a-z]+", text.lower()))
    values = [(vocab[w], n * vocab[w][0]) for w, n in counts.items() if w in vocab]
    norm = math.sqrt(sum(x*x for _, x in values))
    if not norm:
        return None
    scores = [b + sum(row[i+1]*x for row, x in values)/norm
              for i, b in enumerate(model["bias"])]
    exps = [math.exp(s - max(scores)) for s in scores]
    return dict(zip(model["labels"], [v/sum(exps) for v in exps]))
