"""An orchestrator that hands a coding task to the OpenAI Codex CLI.

Codex runs as its own program; inspectai reads its `codex exec --json` events
and records each command, file change and message under the Codex node.

    npm install -g @openai/codex   # then sign in: codex login
    pip install inspectai-cli
    inspectai lineage run codex_agent.py
"""

import inspectai
from inspectai.integrations.codex import run_codex


@inspectai.agent("orchestrator")
def review_repo(path: str) -> str:
    summary = run_codex("Summarize the structure of this repository in 5 bullet points.", cwd=path,
                        args=["--skip-git-repo-check"])
    risks = run_codex("List the 3 riskiest functions in this repository and why. Do not change files.",
                      cwd=path, args=["--skip-git-repo-check"], name="codex reviewer")
    return summary + "\n\n" + risks


if __name__ == "__main__":
    print(review_repo("."))
