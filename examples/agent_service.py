"""A mock agentic web service for trying `linewatch lineage request`.

POST /tasks runs an orchestrator agent. It calls a researcher agent in-process
for each topic, then calls the writer agent through HTTP (POST /agents/write),
the way a separate agent service would be called. No real model is used.

    pip install fastapi uvicorn requests
    linewatch lineage serve -- uvicorn agent_service:app --port 8000      # terminal 1 (in examples/)
    linewatch lineage request http://127.0.0.1:8000/tasks \\
        -d '{"goal": "Brief on battery storage", "topics": ["cost trends", "grid deployments"]}'
"""

import os
import time

import requests
from fastapi import FastAPI
from pydantic import BaseModel

SELF_URL = os.environ.get("AGENT_SERVICE_URL", "http://127.0.0.1:8000")

app = FastAPI()


class Task(BaseModel):
    goal: str
    topics: list[str] = []
    audience: str = "general"


class Draft(BaseModel):
    notes: list[dict]
    audience: str


def fake_llm(prompt: str, delay: float = 0.1) -> str:
    time.sleep(delay)
    return f"<answer to: {prompt[:40]}>"


class ResearchAgent:
    name = "researcher"

    def run(self, topic: str) -> dict:
        return {"topic": topic, "notes": fake_llm(f"Research {topic}")}


class WriterAgent:
    name = "writer"

    def run(self, notes: list, audience: str) -> str:
        return fake_llm(f"Write for {audience}: {[n['notes'] for n in notes]}", delay=0.2)


class OrchestratorAgent:
    name = "orchestrator"

    def run(self, task: Task) -> dict:
        notes = [ResearchAgent().run(t) for t in task.topics]
        # The writer lives behind an HTTP endpoint, like a separate agent service.
        resp = requests.post(f"{SELF_URL}/agents/write", json={"notes": notes, "audience": task.audience}, timeout=30)
        resp.raise_for_status()
        return {"goal": task.goal, "draft": resp.json()["draft"]}


@app.post("/tasks")
def create_task(task: Task) -> dict:
    return OrchestratorAgent().run(task)


@app.post("/agents/write")
def write(draft: Draft) -> dict:
    return {"draft": WriterAgent().run(draft.notes, draft.audience)}
