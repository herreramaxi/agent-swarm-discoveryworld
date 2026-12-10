from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.messages import SystemMessage

from a4ai_project.agents.agentic.common.skills.manager import SkillsManager
from a4ai_project.agents.agentic.common.skills.tools import (
    load_skill,
    make_load_skill_tool,
)


#ref: Based on https://docs.langchain.com/oss/python/langchain/multi-agent/skills-sql-assistant#view-complete-skill-definitions
@dataclass
class SkillMiddleware(AgentMiddleware):
    """Middleware that injects skill descriptions into the system prompt."""

    skills_location: str | Path | None = None
    skills: list[Any] = field(default_factory=list)
    _cached_addendum: str | None = field(default=None, init=False, repr=False)

    # Default class-level tool registration; rebound in __post_init__ if skills_location is set
    tools = [load_skill]

    def __post_init__(self) -> None:
        self.tools = [
            load_skill
            if self.skills_location is None
            else make_load_skill_tool(self.skills_location)
        ]

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Sync: Inject skill descriptions into system prompt (cached once per agent instance)."""
        if self._cached_addendum is None:
            sm = SkillsManager(self.skills_location)
            self._cached_addendum = sm.generate_system_prompt()
        # Append to system message content blocks
        new_content = list(request.system_message.content_blocks) + [
            {"type": "text", "text": self._cached_addendum}
        ]
        new_system_message = SystemMessage(content=new_content)
        modified_request = request.override(system_message=new_system_message)
        return handler(modified_request)
