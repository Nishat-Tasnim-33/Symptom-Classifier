"""Synthesizes a symptom -> disease dataset with realistic per-disease
symptom signatures plus noise, so the project is runnable without an
external download. Swap this out for a real CSV any time."""
import numpy as np
import pandas as pd

SYMPTOMS = [
    "fever", "cough", "fatigue", "headache", "sore_throat",
    "shortness_of_breath", "nausea", "joint_pain", "rash", "chills",
]

DISEASE_SIGNATURES = {
    "flu": ["fever", "cough", "fatigue", "chills"],
    "common_cold": ["cough", "sore_throat", "headache"],
    "migraine": ["headache", "nausea"],
    "covid19": ["fever", "cough", "shortness_of_breath", "fatigue"],
    "dengue": ["fever", "joint_pain", "rash", "fatigue"],
}


def generate(n_per_class=400, noise_prob=0.12, seed=42):
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for disease, sig in DISEASE_SIGNATURES.items():
        for _ in range(n_per_class):
            row = {s: 0 for s in SYMPTOMS}
            for s in sig:
                row[s] = 1 if rng.random() > 0.15 else 0
            for s in SYMPTOMS:
                if rng.random() < noise_prob:
                    row[s] = 1 - row[s]
            rows.append(row)
            labels.append(disease)
    df = pd.DataFrame(rows)
    df["disease"] = labels
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv("symptoms.csv", index=False)
    print("Wrote symptoms.csv with", len(df), "rows")
