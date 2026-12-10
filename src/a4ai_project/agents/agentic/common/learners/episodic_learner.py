from dataclasses import dataclass
from pathlib import Path

from langchain.chat_models import BaseChatModel

from a4ai_project.agents.agentic.common.episodic.manager import (
    EpisodeReflection,
    EpisodicMemoryManager,
)

EPISODIC_SYSTEM_PROMPT = """Write a concise Reflexion-style post-mortem on this completed multi-agent DiscoveryWorld episode for Episodic Memory.
- Scope (Episodic Memory, NOT Procedural SOP): do NOT restate full step-by-step task workflows (Procedural Skills already store the SOP). Focus strictly on concrete tactical lessons from this run: action-precondition traps, step-budget pacing bottlenecks, verification checks, and coordination/handoff friction.
- Keep takeaways generic across world seeds: no UUIDs, coordinates, specific numerical readings/formulas, or one-off answers, and never claim a single specific instrument, property, channel, or specimen is always causal across runs (highlight pitfalls like trusting an unverified 2-point fit or skipping candidate instruments instead).
- Runtime agents only observe the world and `taskProgress` via `get_observation` (never `<SCORECARD>` or rubrics); express advice strictly in observable world actions."""


@dataclass
class EpisodicLearner:
    model: BaseChatModel
    episodic_location: str | Path | None = None

    def learn(self, task_description: str, digest: str) -> EpisodeReflection:
        structured_llm = self.model.with_structured_output(EpisodeReflection)
        reflection = structured_llm.invoke(
            [
                {"role": "system", "content": EPISODIC_SYSTEM_PROMPT},
                {"role": "user", "content": digest},
            ]
        )
        EpisodicMemoryManager(self.episodic_location).add(task_description, reflection)
        return reflection
