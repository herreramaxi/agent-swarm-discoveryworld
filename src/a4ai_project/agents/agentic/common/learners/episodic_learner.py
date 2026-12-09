from dataclasses import dataclass
from pathlib import Path

from langchain.chat_models import BaseChatModel

from a4ai_project.agents.agentic.common.episodic.manager import (
    EpisodeReflection,
    EpisodicMemoryManager,
)

EPISODIC_SYSTEM_PROMPT = """Reflect on this completed multi-agent DiscoveryWorld episode to store concise takeaways for similar future episodes.
- Capture what worked (effective tactics, role splits, handoffs) and what to avoid (errors, unmet preconditions, wasted steps).
- Keep takeaways generic across world seeds: no UUIDs, coordinates, specific numerical readings/formulas, or one-off answers, and never assert that one specific instrument, property, channel, or specimen is always causal across runs (record how to systematically test and verify candidates instead).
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
