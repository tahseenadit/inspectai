"""Three mock agents: an orchestrator that calls a researcher and a writer.

No LLM or network is used: the "model" is a fake that sleeps and builds text,
so you can try call tracking anywhere.

    linewatch lineage run examples/agents_demo.py
    linewatch lineage run examples/agents_demo.py --async      # researchers run in parallel
    linewatch lineage run -a "*search_tool" examples/agents_demo.py   # also track the tool
"""

import asyncio
import sys
import time

DEMO_TASK = {
    "goal": "Write a short brief on battery storage",
    "topics": ["lithium-ion cost trends", "grid-scale deployments"],
    "audience": "investors",
}


def fake_llm(prompt: str, delay: float = 0.15) -> str:
    """Stand-in for a model call."""
    time.sleep(delay)
    return f"<answer to: {prompt[:40]}>"


def search_tool(query: str) -> list:
    """Stand-in for a web search tool."""
    time.sleep(0.05)
    return [f"{query} - source {i}" for i in range(3)]


class ResearchAgent:
    name = "researcher"

    def run(self, topic: str) -> dict:
        hits = search_tool(topic)
        notes = fake_llm(f"Summarize findings about {topic}: {hits}")
        cache = [topic * 1000 for _ in range(2000)]  # some memory to show up in the report
        return {"topic": topic, "notes": notes, "sources": len(hits), "cache_items": len(cache)}

    async def arun(self, topic: str) -> dict:
        await asyncio.sleep(0.05)
        hits = search_tool(topic)
        await asyncio.sleep(0.15)
        return {"topic": topic, "notes": f"<async notes on {topic}>", "sources": len(hits)}


class WriterAgent:
    name = "writer"

    def run(self, research: list, audience: str) -> str:
        bullet_points = "; ".join(r["notes"] for r in research)
        return fake_llm(f"Write for {audience}: {bullet_points}", delay=0.25)


class OrchestratorAgent:
    name = "orchestrator"

    def __init__(self) -> None:
        self.researcher = ResearchAgent()
        self.writer = WriterAgent()

    def run(self, task: dict) -> str:
        research = [self.researcher.run(topic) for topic in task["topics"]]
        return self.writer.run(research, audience=task["audience"])

    async def arun(self, task: dict) -> str:
        research = await asyncio.gather(*(self.researcher.arun(t) for t in task["topics"]))
        return self.writer.run(list(research), audience=task["audience"])


if __name__ == "__main__":
    orchestrator = OrchestratorAgent()
    if "--async" in sys.argv:
        print(asyncio.run(orchestrator.arun(DEMO_TASK)))
    else:
        print(orchestrator.run(DEMO_TASK))
