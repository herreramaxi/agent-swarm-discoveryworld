from dataclasses import dataclass

from a4ai_project.agents.agentic.AgentSwarm.environment.environment_manager import (
    SharedEnvironment,
)
from a4ai_project.agents.agentic.AgentSwarmV2.library.blackboard import Blackboard


@dataclass
class AgentSwarmContext:
    agent_idx: int
    agent_nickname: str
    environment: SharedEnvironment
    blackboard: Blackboard | None
