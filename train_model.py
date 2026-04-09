from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier


def train_and_save_model() -> None:
    data = load_iris(as_frame=False)
    X = data.data
    y = [data.target_names[idx] for idx in data.target]

    model = RandomForestClassifier(
        n_estimators=120,
        random_state=42,
    )
    model.fit(X, y)

    output_path = Path(__file__).resolve().parent / "model.joblib"
    joblib.dump(model, output_path)
    print(f"Modelo guardado en: {output_path}")


if __name__ == "__main__":
    train_and_save_model()
