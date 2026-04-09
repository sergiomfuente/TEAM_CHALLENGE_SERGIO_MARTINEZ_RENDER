# TEAM CHALLENGE - API de Modelo con Flask

Ultimo Team Challenge del Bootcamp

## 1) Que incluye

- `GET /` landing con instrucciones de uso.
- `GET /predict` endpoint de prediccion por query params (compatible con `requests.get`).
- `model.joblib` generado a partir del script `train_model.py`.
- Endpoint (`/version`) para demo de redespliegue.

## 2) Estructura

- `app.py`: API Flask.
- `train_model.py`: entrena y guarda el modelo.
- `requirements.txt`: dependencias.
- `render.yaml`: configuracion de despliegue en Render.

## 3) Ejecutar en local

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python train_model.py
python app.py
```

API local: `http://127.0.0.1:5000`

## 4) Probar endpoints

### Landing

```bash
curl "http://127.0.0.1:5000/"
```

### Prediccion

```bash
curl "http://127.0.0.1:5000/predict?sepal_length=5.1&sepal_width=3.5&petal_length=1.4&petal_width=0.2"
```

### Desde Python (`requests.get`)

```python
import requests

url = "http://127.0.0.1:5000/predict"
params = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}

res = requests.get(url, params=params, timeout=30)
print(res.status_code)
print(res.json())
```

## 5) Como se despliega en Render

1. En Render: `New +` -> `Blueprint`.
2. Seleccionar el repo (Render detecta `render.yaml`).
3. Deploy.
4. Probar:
   - `https://team-challenge-model-api-n73t.onrender.com/`
   - `https://team-challenge-model-api-n73t.onrender.com/predict?sepal_length=5.1&sepal_width=3.5&petal_length=1.4&petal_width=0.2`
   - `https://team-challenge-model-api-n73t.onrender.com/version`

