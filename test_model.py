import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from main import app, Image, predict, data

client = TestClient(app)
cases = [json.loads(s) for s in Path("tests/cases.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("case", cases, ids=[str(c["index"]) for c in cases])
def test_vote(case):
    sample = data["samples"][case["index"]]
    actual = predict(Image(pixels=sample["pixels"]))
    assert actual["digit"] == case["prediction"]
    assert sample["label"] == case["truth"]
    assert sum(actual["votes"].values()) == 5
    assert actual["neighbors"] == case["nearest"]


@pytest.mark.parametrize(
    "pixels", [[0] * 64, [1] * 63, [17] * 64, [True] * 64, [-1] * 64, [5] * 65]
)
def test_reject(pixels):
    assert client.post("/api/predict", json={"pixels": pixels}).status_code == 422


def test_service():
    assert client.get("/").is_success
    assert len(client.get("/api/metrics").json()) == 3
    assert client.get("/api/health").json()["training_rows"] == 1437
    assert client.post(
        "/api/predict", json={"pixels": data["samples"][0]["pixels"]}
    ).is_success


def test_accuracy():
    hits = sum(
        predict(Image(pixels=x["pixels"]))["digit"] == x["label"]
        for x in data["samples"]
    )
    assert hits == 354
