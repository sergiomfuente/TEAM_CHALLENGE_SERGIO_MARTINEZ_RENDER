from __future__ import annotations

from pathlib import Path

import joblib
from flask import Flask, jsonify, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"


app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "No se encontro model.joblib. Ejecuta: python train_model.py"
        )
    return joblib.load(MODEL_PATH)


model = load_model()
FEATURES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]


@app.get("/")
def home():
    return jsonify(
        {
            "message": "API de despliegue de modelo (Flask)",
            "how_to_predict": {
                "method": "GET",
                "endpoint": "/predict",
                "query_params": FEATURES,
                "example": "/predict?sepal_length=5.1&sepal_width=3.5&petal_length=1.4&petal_width=0.2",
            },
            "notes": [
                "Si falta un parametro, la API devuelve error 400.",
                "El modelo cargado es un clasificador de Iris.",
            ],
        }
    )


@app.get("/predict")
def predict():
    missing = [feature for feature in FEATURES if feature not in request.args]
    if missing:
        return (
            jsonify(
                {
                    "error": "Faltan parametros obligatorios.",
                    "missing": missing,
                    "expected_params": FEATURES,
                }
            ),
            400,
        )

    try:
        values = [float(request.args[feature]) for feature in FEATURES]
    except ValueError:
        return (
            jsonify({"error": "Todos los parametros deben ser numericos (float)."}),
            400,
        )

    prediction = model.predict([values])[0]
    probabilities = model.predict_proba([values])[0]

    return jsonify(
        {
            "input": {feature: value for feature, value in zip(FEATURES, values)},
            "prediction": str(prediction),
            "probabilities": {
                str(label): round(float(prob), 4)
                for label, prob in zip(model.classes_, probabilities)
            },
        }
    )

@app.get("/version")
def version():
    return jsonify({"app_version": "v2-demo", "status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
