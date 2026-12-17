"""Three Claude agents built on the Claude API (Anthropic Python SDK).

An orchestrator asks a researcher for notes on each topic, then a writer for
the brief. Every agent is a real Claude call.

    pip install anthropic inspectai-cli
    export ANTHROPIC_API_KEY=sk-ant-...   # key from console.anthropic.com (or `ant auth login`, see README)
    inspectai lineage run -a "*Messages.create=claude call" claude_api_agents.py
"""

import anthropic

MODEL = "claude-opus-5-5"
client = anthropic.Anthropic()


def ask_claude(system: str, prompt: str) -> str:
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if Claude declines, the API retries on a fallback model
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        return "(declined)"
    return "".join(block.text for block in response.content if block.type == "text")


class ResearchAgent:
    name = "researcher"

    def run(self, topic: str) -> str:
        return ask_claude("You are a research assistant. Reply with 3 short bullet points.",
                          f"Key facts about: {topic}")


class WriterAgent:
    name = "writer"

    def run(self, notes: list, audience: str) -> str:
        return ask_claude("You write short, clear briefs.",
                          f"Write a 100-word brief for {audience} from these notes:\n\n" + "\n\n".join(notes))


class OrchestratorAgent:
    name = "orchestrator"

    def run(self, goal: str, topics: list) -> str:
        notes = [ResearchAgent().run(topic) for topic in topics]
        return WriterAgent().run(notes, audience="investors")


if __name__ == "__main__":
    print(OrchestratorAgent().run("Brief on battery storage", ["lithium-ion cost trends", "grid-scale storage"]))
