from dataclasses import dataclass

from a4ai_project.agents.agentic.AgentSwarm.environment.environment_manager import (
    SharedEnvironment,
)
from a4ai_project.agents.agentic.AgentSwarmV3.library.blackboard import Blackboard
from a4ai_project.agents.agentic.AgentSwarmV3.library.phase_barrier import PhaseBarrier


@dataclass
class AgentSwarmContext:
    agent_idx: int
    agent_nickname: str
    environment: SharedEnvironment
    step_barrier: PhaseBarrier
    max_num_steps: int
    blackboard: Blackboard | None = None
