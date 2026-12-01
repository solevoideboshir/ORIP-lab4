import json
from locust import HttpUser, task, between

class HousingUser(HttpUser):
    wait_time = between(0.1, 0.5)  # интервал между запросами от одного пользователя

    @task
    def predict_housing(self):
        # Пример валидного payload для California Housing 
        payload = {
            "MedInc": 3.85,
            "HouseAge": 28.0,
            "AveRooms": 5.2,
            "AveBedrms": 1.05,
            "Population": 1420.0,
            "AveOccup": 3.1,
            "Latitude": 34.05,
            "Longitude": -118.24
        }
        self.client.post("/predict", json=payload)