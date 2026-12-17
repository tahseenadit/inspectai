"""A Claude Agent SDK (Claude Code) agent that delegates to two subagents.

Subagents and tools run inside Claude Code, so inspectai records them through
the SDK's hooks.

    pip install claude-agent-sdk inspectai
    export ANTHROPIC_API_KEY=sk-ant-...   # key from console.anthropic.com (or `ant auth login`, see README)
    inspectai lineage run claude_agent_sdk_agents.py
"""

import asyncio

from claude_agent_sdk import AgentDefinition, ClaudeAgentOptions, ResultMessage, query

from inspectai.integrations.claude_agent_sdk import lineage_hooks


async def main() -> None:
    options = ClaudeAgentOptions(
        model="claude-opus-5-5",
        agents={
            "researcher": AgentDefinition(
                description="Finds facts about one topic. Use it once per topic.",
                prompt="You research one topic and reply with 3 short bullet points.",
                tools=["WebSearch"],
            ),
            "writer": AgentDefinition(
                description="Writes the final brief from research notes.",
                prompt="You write short, clear briefs from the notes you are given.",
            ),
        },
        allowed_tools=["Agent", "WebSearch"],
        hooks=lineage_hooks(name="orchestrator"),
    )
    prompt = ("Write a 100-word brief for investors on battery storage. Use the researcher subagent for "
              "'lithium-ion cost trends' and for 'grid-scale storage', then the writer subagent.")
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, ResultMessage):
            print(message.result)


if __name__ == "__main__":
    asyncio.run(main())
