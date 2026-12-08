from locust import HttpUser, task, between


class ApiUser(HttpUser):
    wait_time = between(0.5, 1.5)

    @task(1)
    def health(self):
        self.client.get("/health")

    @task(4)
    def analyze(self):
        self.client.post("/analyze", json={"brand": "Nike shoes"})
