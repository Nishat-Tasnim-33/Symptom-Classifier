# Multi-Label Medical Symptom-to-Disease Classifier

Given a set of symptoms, predicts the most likely condition(s) —
comparing a classical ML baseline against a small neural network, the
same "compare against baselines" structure used in your published
papers.

## How it works
1. `data.py` builds a synthetic-but-medically-plausible symptom/disease
   dataset (each disease has a characteristic symptom pattern with
   realistic noise) so the project runs immediately with no download.
2. `train.py` trains and compares:
   - Random Forest (classical ML baseline)
   - a small Keras MLP (deep learning model)
3. Reports accuracy, F1, and a confusion matrix for both, saved as
   `comparison_report.txt` — mirroring the SOTA-comparison-table format
   from your PolypNet paper.

## Run it
```bash
pip install -r requirements.txt
python train.py
```

## Swap in a real dataset
Replace `data.py`'s generator with a `pandas.read_csv(...)` call on any
symptom-checker dataset (e.g. from Kaggle) — the training code doesn't
change.
