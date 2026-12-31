"""Compare all held-out predictions against a running deployment."""
import sys
import json
from pathlib import Path
import httpx

if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv)>1 else "http://localhost:8512"
    samples = json.loads(Path("docs/model.json").read_text())["samples"]
    hits = 0
    with httpx.Client(base_url=base, timeout=30) as client:
        for s in samples:
            res = client.post("/api/predict", json={"pixels":s["pixels"]})
            res.raise_for_status()
            hits += res.json()["digit"] == s["label"]
    print(hits, "/", len(samples))
    assert hits == 354
