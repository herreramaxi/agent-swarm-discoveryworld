from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.messages import SystemMessage

from a4ai_project.agents.agentic.common.episodic.manager import EpisodicMemoryManager


@dataclass
class EpisodicMiddleware(AgentMiddleware):
    """Recalls similar past episodes once per run and appends takeaways to the system prompt."""

    episodic_location: str | Path | None = None
    _manager: EpisodicMemoryManager = field(init=False, repr=False)
    _cached: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._manager = EpisodicMemoryManager(self.episodic_location)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        if self._cached is None:
            query = request.messages[0].text if request.messages else ""
            self._cached = self._manager.recall_prompt(query)

        if not self._cached:
            return handler(request)

        new_content = [
            *request.system_message.content_blocks,
            {"type": "text", "text": self._cached},
        ]
        return handler(
            request.override(system_message=SystemMessage(content=new_content))
        )
