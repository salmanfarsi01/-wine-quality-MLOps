# src/app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from prometheus_client import make_asgi_app, Counter, Histogram

app = FastAPI()

# Load Model
model = joblib.load('model.joblib')

# --- Monitoring Metrics ---
# Count total predictions
PREDICTION_COUNT = Counter('prediction_count', 'Total number of predictions')
# Track distribution of predicted values (to detect drift)
PREDICTION_VALUE_HISTOGRAM = Histogram('prediction_value', 'Distribution of predicted wine quality')

# Input Schema
class WineInput(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float

# Expose Prometheus Metrics endpoint
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

@app.post("/predict")
def predict(wine: WineInput):
    data = pd.DataFrame([wine.dict()])
    
    try:
        prediction = model.predict(data)[0]
        
        # Log metrics
        PREDICTION_COUNT.inc()
        PREDICTION_VALUE_HISTOGRAM.observe(prediction)
        
        return {"quality_prediction": prediction}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))