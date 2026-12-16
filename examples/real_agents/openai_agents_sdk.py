"""OpenAI Agents SDK: a triage agent that hands off to specialists and calls a tool.

    pip install openai-agents inspectai
    export OPENAI_API_KEY=...
    inspectai lineage run openai_agents_sdk.py
"""

import asyncio

from agents import Agent, Runner, function_tool

from inspectai.integrations import openai_agents


@function_tool
def lookup_order(order_id: str) -> str:
    """Look up an order's status."""
    return f"Order {order_id} shipped yesterday."


billing = Agent(name="billing agent", instructions="Answer billing questions briefly.")
orders = Agent(name="orders agent", instructions="Answer order questions. Use lookup_order.",
               tools=[lookup_order])
triage = Agent(name="triage agent", instructions="Hand off to the right specialist.",
               handoffs=[billing, orders])


async def main() -> None:
    openai_agents.install(model_calls=True)  # also show each model call
    result = await Runner.run(triage, "Where is my order 1234?")
    print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())
