"""Reproduce the holdout study and export the exact neighbors used for inference."""

from pathlib import Path
import json
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier


def build():
    X, y = load_digits(return_X_y=True)
    a, b, c, d = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scores = []
    for name, model in [
        ("5-neighbor vote", KNeighborsClassifier(5, algorithm="kd_tree")),
        ("Random forest", RandomForestClassifier(n_estimators=120, random_state=42)),
        ("Logistic regression", LogisticRegression(max_iter=3000)),
    ]:
        pred = model.fit(a, c).predict(b)
        report = dict(
            model=name,
            accuracy=accuracy_score(d, pred),
            precision=precision_score(d, pred, average="macro"),
            recall=recall_score(d, pred, average="macro"),
        )
        print(report)
        scores.append(dict(**report, confusion=confusion_matrix(d, pred).tolist()))
    data = dict(
        train=a.astype(int).tolist(),
        labels=c.tolist(),
        scores=scores,
        samples=[
            dict(pixels=x.astype(int).tolist(), label=int(y)) for x, y in zip(b, d)
        ],
    )
    Path("docs/model.json").write_text(json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    build()
