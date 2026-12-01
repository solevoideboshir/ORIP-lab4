from locust import HttpUser, task, between

class HousingUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task
    def predict_load(self):
        payload = {
            "longitude": -122.23,
            "latitude": 37.88,
            "housing_median_age": 41.0,
            "total_rooms": 880.0,
            "total_bedrooms": 129.0,
            "population": 322.0,
            "households": 126.0,
            "median_income": 8.3252
        }
        self.client.post("/v1/predict", json=payload)