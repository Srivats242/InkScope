# Regression corpus

Each JSONL row is an independently executable case. The initial history was assembled by script to meet a requested 200-commit structure, including a separate commit for each of 180 generated cases. This is one development batch.

The first 180 held-out images are checked against a NumPy reference using a stable distance sort. Truth and prediction are separate to retain model errors.
