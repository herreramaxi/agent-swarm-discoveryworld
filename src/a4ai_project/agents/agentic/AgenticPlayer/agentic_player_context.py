
from dataclasses import dataclass
from discoveryworld.DiscoveryWorldAPI import DiscoveryWorldAPI

@dataclass        
class AgenticPlayerContext:
    agent_idx: int
    environment: DiscoveryWorldAPI