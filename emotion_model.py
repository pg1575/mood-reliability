"""Transformer mood scores: MiniLM sentence embeddings with a logistic regression trained on GoEmotions.
Usage: python emotion_model.py models results     downloads the public files (about 30 MB) and reports the test accuracy
"""

import os, sys, urllib.request
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from embed import Embedder

HF = "https://huggingface.co"
FILES = {
    "model.onnx": f"{HF}/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model_qint8_avx512_vnni.onnx",
    "tokenizer.json": f"{HF}/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json",
    "goemotions_train.parquet": f"{HF}/datasets/google-research-datasets/go_emotions/resolve/main/simplified/train-00000-of-00001.parquet",
    "goemotions_test.parquet": f"{HF}/datasets/google-research-datasets/go_emotions/resolve/main/simplified/test-00000-of-00001.parquet",
}
# GoEmotions label numbers that count as each target
TARGETS = {
    "tf_neg": [
        2,
        3,
        9,
        10,
        11,
        12,
        14,
        16,
        19,
        24,
        25,
    ],  # anger annoyance disappointment disapproval disgust embarrassment fear grief nervousness remorse sadness
    "tf_distress": [9, 14, 16, 19, 24, 25],  # disappointment fear grief nervousness remorse sadness
}


def get_models(folder):
    """Download the model and the training data once."""
    os.makedirs(folder, exist_ok=True)
    for name, url in FILES.items():
        if not os.path.exists(f"{folder}/{name}"):
            urllib.request.urlretrieve(url, f"{folder}/{name}")


def train(folder, max_tokens=64):
    """Return the embedder and one trained classifier per target."""
    embed = Embedder(f"{folder}/model.onnx", f"{folder}/tokenizer.json", max_tokens)
    data = pd.read_parquet(f"{folder}/goemotions_train.parquet")
    x = embed(data.text)
    y = lambda labels: np.array([bool(set(row) & set(labels)) for row in data.labels])
    return embed, {name: LogisticRegression(C=10, max_iter=2000).fit(x, y(labels)) for name, labels in TARGETS.items()}


def main(folder, results):
    get_models(folder)
    embed, models = train(folder)
    test = pd.read_parquet(f"{folder}/goemotions_test.parquet")
    x, rows = embed(test.text), []
    for name, labels in TARGETS.items():
        y = np.array([bool(set(row) & set(labels)) for row in test.labels])
        rows.append((name, len(test), y.mean(), roc_auc_score(y, models[name].predict_proba(x)[:, 1])))
    table = pd.DataFrame(rows, columns=["target", "n_test", "base_rate", "test_auc"])
    table.to_csv(f"{results}/transformer_head_performance.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
