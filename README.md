# InkScope

**[Live demo on Render](https://inkscope-o1ah.onrender.com/)** · [GitHub Pages backup](https://srivats242.github.io/InkScope/)

Draw a digit or try a held-out example. The live app sends the 64 pixel values to FastAPI. The backup runs the same five-neighbor vote in your browser.

The free Render service may take about a minute to wake up. Use the backup for immediate access.

Draw a digit, inspect its five nearest training examples and compare three models. Try example uses a held-out image.

## How it works

The stratified split uses seed 42, 1,437 training images and 360 held-out images. Features are 64 grayscale values on a 0–16 scale. Precision and recall use macro averaging.

| Model | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| 5 nearest neighbors | 98.33% | 98.34% | 98.31% |
| Random forest | 96.11% | 96.20% | 96.07% |
| Logistic regression | 95.83% | 95.87% | 95.80% |

The same holdout was used to compare models. These scores do not estimate freehand accuracy. Off-center strokes and input other than digits can be misclassified. Run `pip install -r requirements-dev.txt` and `python train.py` to reproduce the export. The browser and API rank by squared Euclidean distance with stable training order and prefer the lower label for tied votes.

Data adapted into JSON from E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via scikit-learn.

## Run the full service

Open http://localhost:8512 and try an example. Visit /api/docs for interactive requests. POST /api/predict accepts a pixels array containing 64 integers in row-major order. GET /api/metrics includes the confusion matrices. GET /api/health returns the training size.

```sh
docker compose up --build
```

For a standalone Docker service use the included Dockerfile and expose port 7860. The demo has no paid dependencies.

## Verification

The local run passed 188 tests. To repeat with Python 3.11 in an isolated environment, run the following from this folder.

```sh
pip install -r requirements.txt pytest httpx
python -m pytest -q
```

The initial Git history was generated as a single batch with 180 individually committed regression examples. See [case design](tests/README.md).
