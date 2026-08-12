"""Trains and compares a Random Forest baseline vs a small MLP for
symptom -> disease classification."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from tensorflow import keras
from tensorflow.keras import layers

from data import generate, SYMPTOMS


def main():
    df = generate()
    X = df[SYMPTOMS].values.astype(float)
    le = LabelEncoder()
    y = le.fit_transform(df["disease"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Baseline: Random Forest ---
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    rf_report = classification_report(y_test, rf_preds, target_names=le.classes_)

    # --- Deep learning: small MLP ---
    model = keras.Sequential([
        layers.Input(shape=(X.shape[1],)),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(len(le.classes_), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(X_train, y_train, epochs=30, batch_size=16, verbose=0,
              validation_split=0.1)
    mlp_preds = np.argmax(model.predict(X_test), axis=1)
    mlp_report = classification_report(y_test, mlp_preds, target_names=le.classes_)

    report = (
        "=== Random Forest (baseline) ===\n" + rf_report +
        "\n=== MLP (deep learning) ===\n" + mlp_report
    )
    print(report)
    with open("comparison_report.txt", "w") as f:
        f.write(report)


if __name__ == "__main__":
    main()
