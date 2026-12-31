# Signal-Preserving Selective Unlearning for Cyber-Financial Security

Official pure-Python implementation for **"Beyond Blind Deletion: Signal-Preserving Selective Unlearning for Cyber-Financial Security and Growth Pattern Distinction"**.

## Files Included
- `multi_test.py`: Reproduces Table I (Feature Bifurcation Audit) and Table II (Multi-Domain Synthetic Benchmarks A, B, and C).
- `real_kaggle_test.py`: Reproduces Table III on the real-world ULB Credit Card Fraud dataset.
- `unlearn_engine.py`: Standalone modular bifurcation and selective unlearning engine.
- `api_server.py`: JSON REST API (`POST /analyze`) for web/mobile UI integration.

## How to Run (Python 3.8+, Zero External Libraries Needed)
- Run synthetic multi-domain benchmarks: `python multi_test.py`
- Run real credit card validation: Download `creditcard.csv` from the [ULB Credit Card Fraud Dataset on Kaggle](https://kaggle.com), place it in this folder, and run `python real_kaggle_test.py`.
