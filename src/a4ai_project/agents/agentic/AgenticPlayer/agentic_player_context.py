
from dataclasses import dataclass
from a4ai_project.agents.agentic.AgentSwarm.environment.environment_manager import SharedEnvironment

@dataclass        
class AgenticPlayerContext:
    agent_idx: int
    environment: SharedEnvironment