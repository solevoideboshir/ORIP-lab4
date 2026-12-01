import os
import time
from contextlib import asynccontextmanager
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

# --- МЕТРИКИ PROMETHEUS ---
REQUEST_COUNT = Counter(
    "http_requests_total", 
    "Total HTTP Requests", 
    ["method", "endpoint", "http_status"]
)
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds", 
    "HTTP Request Latency", 
    ["endpoint"]
)

ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Загрузка ONNX модели при старте
    model_path = "model.onnx"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
    
    with open(model_path, "rb") as f:
        model_bytes = f.read()
    
    ml_models["onnx_session"] = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    print(">>> ONNX model loaded into memory (Singleton lifespan initialized).")
    yield
    ml_models.clear()
    print(">>> ONNX session cleared.")

app = FastAPI(
    title="California Housing ONNX Inference API with Prometheus",
    version="1.0.0",
    lifespan=lifespan
)

class HousingRequestData(BaseModel):
    longitude: float = Field(..., description="Longitude coordinate")
    latitude: float = Field(..., description="Latitude coordinate")
    housing_median_age: float = Field(..., gt=0, description="Housing median age")
    total_rooms: float = Field(..., gt=0, description="Total rooms")
    total_bedrooms: float = Field(..., gt=0, description="Total bedrooms")
    population: float = Field(..., gt=0, description="Population")
    households: float = Field(..., gt=0, description="Households")
    median_income: float = Field(..., gt=0, description="Median income")

class HousingResponseData(BaseModel):
    prediction: float = Field(..., description="Predicted median house value")
    model_version: str = Field("1.0.0", description="Model version")

@app.post("/v1/predict", response_model=HousingResponseData)
def predict(payload: HousingRequestData):
    start_time = time.time()
    session = ml_models.get("onnx_session")
    
    if not session:
        REQUEST_COUNT.labels(method="POST", endpoint="/v1/predict", http_status=500).inc()
        raise HTTPException(status_code=500, detail="Model session is not initialized")
    
    try:
        input_data = np.array([[
            payload.longitude,
            payload.latitude,
            payload.housing_median_age,
            payload.total_rooms,
            payload.total_bedrooms,
            payload.population,
            payload.households,
            payload.median_income
        ]], dtype=np.float32)
        
        input_name = session.get_inputs()[0].name
        result = session.run(None, {input_name: input_data})
        prediction_value = float(result[0][0][0] if isinstance(result[0][0], np.ndarray) else result[0][0])
        
        # Фиксируем успешные метрики
        REQUEST_COUNT.labels(method="POST", endpoint="/v1/predict", http_status=200).inc()
        REQUEST_LATENCY.labels(endpoint="/v1/predict").observe(time.time() - start_time)
        
        return HousingResponseData(prediction=prediction_value, model_version="1.0.0")
    
    except Exception as e:
        REQUEST_COUNT.labels(method="POST", endpoint="/v1/predict", http_status=500).inc()
        REQUEST_LATENCY.labels(endpoint="/v1/predict").observe(time.time() - start_time)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
def metrics():
    # Эндпоинт для сбора метрик Prometheus
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/")
def root():
    return {"message": "Housing API is running. Go to /docs for Swagger UI or /metrics for Prometheus metrics."}