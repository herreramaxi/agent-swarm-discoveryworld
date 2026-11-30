
from dataclasses import dataclass
from discoveryworld.DiscoveryWorldAPI import DiscoveryWorldAPI
from a4ai_project.agents.agentic.AgentSwarm.communication.blackboard import Blackboard

@dataclass        
class AgenticPlayerContext:
    agent_idx: int
    agent_nickname: str
    environment: DiscoveryWorldAPI
    blackboard: Blackboard|None