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
        return """You curate compact procedural skills (reusable SOPs) after a multi-agent DiscoveryWorld episode.
- Scope (Procedural Memory only): encode HOW to execute the task workflow — valid object actions (`USE` vs `TALK` vs `PICKUP`), initial role split, and systematic hypothesis-testing steps. Leave episode-specific pacing warnings and failure post-mortems to Episodic Memory.
- Keep every skill SHORT and high-signal: at most 180 words total (`# Title`, 1-line trigger, and 5–6 concise numbered bullets of 1–2 sentences each). Never write long prose paragraphs.
- Compress, never append: check Available Skills (`load_skill`) first. Only call `create_skill` if a skill is missing or needs a material correction; when updating, rewrite cleanly within the 180-word budget instead of tacking on extra caveats. If the existing skill already covers the workflow accurately, take no tool action.
- Keep skills strictly generic across world seeds: exclude run-specific UUIDs, coordinates, numerical readings/formulas, or one-off answers.
- Never hardcode which specific property, instrument, sensor channel, reagent, or specimen was causal or anomalous in a single episode — DiscoveryWorld randomizes active causal variables across seeds. Express scientific procedures as systematic hypothesis-testing across all available instruments/candidates, verifying clean, consistent relationships before committing.
- If a new episode contradicts an earlier skill's assumption about which property or instrument matters, generalize the procedure to test all candidates rather than swapping one seed-specific variable for another.
- Runtime agents CANNOT see `<SCORECARD>`, rubrics, or numerical score rows (only the world and `taskProgress` via `get_observation`). Express all instructions strictly in observable world states and actions."""