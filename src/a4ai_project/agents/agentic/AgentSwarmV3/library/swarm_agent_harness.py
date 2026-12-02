from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from queue import Queue
from typing import Any

from a4ai_project.agents.agentic.AgentSwarmV3.library.blackboard import (
    STOP,
    Blackboard,
)


class SwarmAgentBase(ABC):
    """Generic contract for any continuous ReAct agent participating in a Swarm."""

    agent_idx: int
    agent_nickname: str
    uuid: int

    @abstractmethod
    def invoke(
        self, input: str, blackboard: Blackboard | None = None
    ) -> dict[str, Any]:
        pass


@dataclass
class SwarmAgentHarness:
    """Subscription and execution wrapper for one concurrent Swarm agent."""

    agent: SwarmAgentBase | None = None
    queue: Queue | None = None
    blackboard: Blackboard | None = field(default=None, init=False, repr=False)

    def subscribe(self, blackboard: Blackboard) -> None:
        self.blackboard = blackboard
        self.queue = blackboard.subscribe(self.agent)

    def invoke(self, task: str) -> dict[str, Any] | None:
        if self.agent is None:
            return None
        prompt = (
            f"Blackboard task from system => {task}"
            if self.blackboard is not None
            else task
        )
        try:
            response = self.agent.invoke(prompt, blackboard=self.blackboard)
            print(f"invoke_agent ({self.agent.agent_nickname}): finished")
            return response
        finally:
            if self.blackboard is not None:
                self.blackboard.unsubscribe(self.agent.agent_nickname)


__all__ = ["STOP", "SwarmAgentBase", "SwarmAgentHarness"]
