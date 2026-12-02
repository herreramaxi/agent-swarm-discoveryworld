from typing import TYPE_CHECKING

from a4ai_project.agents.agentic.AgentSwarmV3.library import (
    Blackboard,
    PhaseBarrier,
    Swarm,
)

if TYPE_CHECKING:
    from a4ai_project.agents.agentic.AgentSwarmV3.discovery_agent import DiscoveryAgent
    from a4ai_project.agents.agentic.AgentSwarmV3.runners.swarm_agent_runner import (
        SwarmAgentRunnerV3,
    )
    from a4ai_project.agents.agentic.AgentSwarmV3.runners.swarm_agent_runner_ui import (
        SwarmAgentRunnerUIV3,
    )

__all__ = [
    "Blackboard",
    "DiscoveryAgent",
    "PhaseBarrier",
    "Swarm",
    "SwarmAgentRunnerUIV3",
    "SwarmAgentRunnerV3",
]


def __getattr__(name: str):
    if name == "DiscoveryAgent":
        from a4ai_project.agents.agentic.AgentSwarmV3.discovery_agent import (
            DiscoveryAgent,
        )

        return DiscoveryAgent
    if name == "SwarmAgentRunnerV3":
        from a4ai_project.agents.agentic.AgentSwarmV3.runners.swarm_agent_runner import (
            SwarmAgentRunnerV3,
        )

        return SwarmAgentRunnerV3
    if name == "SwarmAgentRunnerUIV3":
        from a4ai_project.agents.agentic.AgentSwarmV3.runners.swarm_agent_runner_ui import (
            SwarmAgentRunnerUIV3,
        )

        return SwarmAgentRunnerUIV3
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
