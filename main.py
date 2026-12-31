import json
from pathlib import Path
from collections import Counter
from typing import Annotated
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict

root = Path(__file__).parent / "docs"
data = json.loads((root / "model.json").read_text())
app = FastAPI(title="InkScope", docs_url="/api/docs", redoc_url=None)


class Image(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pixels: list[Annotated[int, Field(strict=True, ge=0, le=16)]] = Field(
        min_length=64,
        max_length=64,
        description="8 by 8 row-major grayscale, 0 background, 16 ink",
    )


@app.get("/api/health")
def health():
    return {"training_rows": len(data["labels"])}


@app.get("/api/metrics")
def metrics():
    return data["scores"]


@app.post("/api/predict")
def predict(image: Image):
    from fastapi import HTTPException

    if not any(image.pixels):
        raise HTTPException(422, "Draw a digit first")
    distances = [
        sum((a - b) ** 2 for a, b in zip(row, image.pixels)) for row in data["train"]
    ]
    nearest = sorted(range(len(distances)), key=distances.__getitem__)[:5]
    votes = Counter(data["labels"][i] for i in nearest)
    label = min(votes, key=lambda x: (-votes[x], x))
    return dict(digit=label, votes=votes, neighbors=nearest)


app.mount("/", StaticFiles(directory=root, html=True), name="demo")
