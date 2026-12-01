
from dataclasses import dataclass

from a4ai_project.agents.agentic.AgentSwarm.communication.blackboard import Blackboard
from a4ai_project.agents.agentic.AgentSwarm.environment.environment_manager import SharedEnvironment

@dataclass        
class AgentSwarmContext:
    agent_idx: int
    agent_nickname: str
    environment: SharedEnvironment
    blackboard: Blackboard | None