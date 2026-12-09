from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain.chat_models import BaseChatModel
from langsmith import ContextThreadPoolExecutor

from a4ai_project.agents.agentic.common.middleware.skill_middleware import (
    SkillMiddleware,
)
from a4ai_project.agents.agentic.common.skills.tools import (
    create_skill,
    make_create_skill_tool,
)

_PUBLIC_OUTCOME_KEYS = (
    "taskName",
    "taskDescription",
    "completed",
    "completedSuccessfully",
    "scoreNormalized",
)


def sanitize_scorecard(scorecard: Any) -> Any:
    """Keep only high-level outcome fields, stripping privileged rubric rows, UUIDs, and notes."""
    if isinstance(scorecard, list):
        return [sanitize_scorecard(entry) for entry in scorecard]
    if isinstance(scorecard, dict):
        cleaned: dict[str, Any] = {}
        for key in _PUBLIC_OUTCOME_KEYS:
            if key in scorecard:
                val = scorecard[key]
                cleaned[key] = round(val, 4) if isinstance(val, float) else val
        return cleaned
    return scorecard


def _format_board_message_for_learner(message: Any) -> str:
    """Strip internal scorecard `items:` breakdowns from system messages while keeping outcome summary."""
    body = message.body
    if message.author == "system" and "\nitems:\n" in body:
        body = body.split("\nitems:\n", 1)[0]
    return f"{message.author}: {body}"


def build_episode_digest(
    agents: Sequence[Any], blackboard: Any, scorecard: Any
) -> str:
    """Summarize each agent trajectory in parallel and combine with chronological board log + sanitized outcome."""
    with ContextThreadPoolExecutor(max_workers=max(1, len(agents))) as executor:
        summaries = "\n\n".join(
            executor.map(lambda agent: agent.summarize_episode(), agents)
        )

    summary = f"<EPISODE_SUMMARIES_PER_AGENT>{summaries}</EPISODE_SUMMARIES_PER_AGENT>"
    formatted_messages = [
        _format_board_message_for_learner(m)
        for m in blackboard.read_messages(descending=False)
    ]
    board_messages = (
        "<BOARD_MESSAGES>" + "\n".join(formatted_messages) + "</BOARD_MESSAGES>"
    )
    safe_outcome = sanitize_scorecard(scorecard)
    scorecard_block = (
        f"<SCORECARD>{json.dumps(safe_outcome, indent=4, sort_keys=True)}</SCORECARD>"
    )
    return f"{summary}\n{board_messages}\n{scorecard_block}"


@dataclass
class SkillsLearner:
    model: BaseChatModel
    skills_location: str | Path | None = None

    def learn(self, digest: str):
        write_tool = (
            create_skill
            if self.skills_location is None
            else make_create_skill_tool(self.skills_location)
        )
        learner = create_agent(
            model=self.model,
            tools=[write_tool],
            middleware=[SkillMiddleware(skills_location=self.skills_location)],
            system_prompt=self.get_system_prompt(),
        )

        response = learner.invoke(
            {"messages": [{"role": "user", "content": digest}]}
        )
        return response["messages"][-1].text if response["messages"] else None

    def get_system_prompt(self) -> str:
        return """You curate reusable skills after a multi-agent DiscoveryWorld episode.
- Learn from both successes and failures: turn verified workflows into procedures, and turn action errors, bottlenecks, or unmet preconditions into corrective steps (never save unverified guesses as facts).
- Keep skills strictly generic across world seeds: exclude run-specific UUIDs, coordinates, specific numerical readings/formulas, or one-off answers.
- Never hardcode which specific property, instrument, sensor channel, reagent, or specimen was causal or anomalous in a single episode — DiscoveryWorld randomizes active causal variables across seeds. Express scientific skills as systematic hypothesis-testing procedures that evaluate all available instruments/candidates and verify clean, consistent relationships before committing.
- When refining an existing skill (`load_skill` first), if a new episode contradicts an earlier assumption about which property or instrument matters, generalize the procedure to test all candidates rather than swapping one seed-specific variable for another.
- Runtime agents CANNOT see `<SCORECARD>`, rubrics, or numerical score rows (they only observe the world and `taskProgress` via `get_observation`). Never instruct agents to check a rubric, scorecard, or credit rows; express all instructions in terms of observable world states and actions.
- Check Available Skills first (`load_skill` before editing) so you refine an existing skill rather than creating duplicates.
- Call `create_skill` to create or update a relevant skill, or take no tool action if nothing reusable was learned."""