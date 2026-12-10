import random
from locust import HttpUser, between, task

QUESTIONS = [
    "What risks are covered under the motor insurance policy?",
    "What are the major exclusions under the home insurance policy?",
    "Does international travel insurance cover medical emergencies?",
    "What documents are required to submit a motor insurance claim?",
    "Under what circumstances can an insurance claim be rejected?",
    "Does home insurance cover theft? What conditions apply?",
]

class RagUser(HttpUser):
    wait_time = between(1, 2)

    @task
    def ask(self):
        self.client.post("/query", json={"question": random.choice(QUESTIONS)}, name="/query", timeout=120)