# InkScope

**[Live demo on Render](https://inkscope-o1ah.onrender.com/)** · [GitHub Pages backup](https://srivats242.github.io/InkScope/) · [Test runs](https://github.com/Srivats242/InkScope/actions/workflows/check.yml) · [Interactive API](https://inkscope-o1ah.onrender.com/api/docs)

Draw a digit from 0 to 9. InkScope compares it with labeled handwriting samples and shows the five closest matches. The most common label wins. It recognized **354 of 360 test images** that were set aside before training. Your own drawings may be harder to classify.

[![The first test image and the five nearest training digits. All five neighbors are labeled 5.](media/example.svg)](https://inkscope-o1ah.onrender.com/)

## Inspect a prediction

1. Open the demo in a fresh tab and select **Try example**. The first held-out image is a **5**. All five neighbors vote for 5.
2. Select **Clear**, draw a large centered digit and press **Predict**. Compare the shapes of the neighbors with your strokes.
3. Draw the same digit smaller and off-center. The model compares corresponding pixels directly, so a shift can change the nearest images and the prediction.

The Render app sends 64 intensity values to FastAPI and may take about a minute to wake up. The [backup](https://srivats242.github.io/InkScope/) runs the same voting rule locally in JavaScript.

## Read the result

- **Prediction** is the digit with the most votes. Each of the five closest examples, called neighbors, casts one vote.
- A **3–2 split** means three examples share the winning label and two share another. It does not mean the answer has a 60% chance of being right.
- **Try example** cycles through the test images. The first image is a known 5, so it gives you an easy way to check that the demo is working.

## From drawing to vote

```mermaid
flowchart LR
  Draw[320 by 320 canvas] --> Pool[Aggregate ink in 40 by 40 blocks]
  Pool --> X[64 grayscale values]
  Example[Held-out digit] --> X
  X --> Rank[Rank training rows by distance]
  Model[(1437 training images)] --> Rank
  Rank --> Vote[Five nearest labels]
  Vote --> UI[Digit and neighbor gallery]
```

The [browser](docs/app.js) divides a drawing into an 8 × 8 grid and measures ink coverage on a 0–16 scale. All 64 pixels stay in row-major order to preserve stroke position. The [API](main.py) sums squared differences between matching pixels. Equal distances preserve training order and tied vote counts favor the smaller digit.

A five-to-zero vote describes agreement in this neighborhood. It does not guarantee a correct answer. The model must choose a digit even for an unfamiliar nonblank shape.

## Which model performed best?

[Training](train.py) uses all 1,797 scikit-learn digit images with a stratified 80/20 split, seed 42. Each candidate trains on 1,437 images and predicts the same 360 held-out images. The split keeps roughly the same proportion of each digit in both groups.

| Model | Accuracy | Macro precision | Macro recall |
| --- | ---: | ---: | ---: |
| **5 nearest neighbors** | **98.33%** | **98.34%** | **98.31%** |
| Random forest, 120 trees | 96.11% | 96.20% | 96.07% |
| Logistic regression | 95.83% | 95.87% | 95.80% |

**Accuracy** counts the share of all images labeled correctly. **Precision** asks how often a prediction of a particular digit was right. **Recall** asks how often the model found that digit among its actual examples. The macro averages give each digit equal weight.

The nearest-neighbor model led this comparison and lets readers inspect the examples behind each prediction. Its cost grows with the training set because inference compares the input with every stored row.

### Where the classifier missed

![Confusion matrix. The six errors include three eights, two nines and one six.](media/confusion.svg)

Rows show the actual label and columns show the predicted label. Blank cells are zero. Of the 35 eights, the model called two **1** and one **7**. The remaining errors were a 6 classified as 8 and two 9s classified as 4 and 8.

### Evaluation limits

The training examples and test images are separate. Using the same holdout to compare candidates can make the winning score optimistic. This run used a single split without cross-validation. A stronger follow-up would compare models with stratified folds inside the training set, then evaluate once on a fresh sample of real canvas drawings. Freehand accuracy remains unmeasured.

## For developers

### Reproduce the first API response

Start `docker compose up --build`, open [localhost:8512](http://localhost:8512/) and run this from the repository root with `httpx` installed. The [Dockerfile](Dockerfile) exposes port 7860 inside the container.

```python
import json
from pathlib import Path
import httpx

image = json.loads(Path("docs/model.json").read_bytes())["samples"][0]
response = httpx.post("http://localhost:8512/api/predict",
                      json={"pixels": image["pixels"]})
response.raise_for_status()
print(response.json())
```

```json
{"digit":5,"votes":{"5":5},"neighbors":[910,151,1258,368,534]}
```

The neighbor IDs index the training arrays in [model.json](docs/model.json). Invalid lengths, non-integers, intensities outside 0–16 and all-zero drawings return 422. [Health](https://inkscope-o1ah.onrender.com/api/health) reports the training size. [Metrics](https://inkscope-o1ah.onrender.com/api/metrics) includes all three confusion matrices.

## Data and verification

The [data dictionary](DATA.md) describes the JSON conversion of E. Alpaydin and C. Kaynak’s [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) via scikit-learn, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The figure above renders the exported pixels. To regenerate the export, install `requirements-dev.txt` with pip and run `python train.py`.

**188 tests passed · 100% statement coverage of `main.py`.** The [tests](test_model.py) check 180 exact neighbor lists, six invalid inputs, API behavior and the deployed vote’s accuracy across all 360 held-out examples.

Run the tests from the repository root in a Python 3.11 virtual environment.

```sh
python -m pip install -r requirements.txt pytest httpx coverage
python -m coverage run -m pytest -q
python -m coverage report --include=main.py
```

The coverage figure measures executed statements in `main.py` only. The [test data notes](tests/README.md) explain how the examples were generated. The original history was assembled in one batch, including 180 separate regression case commits.
