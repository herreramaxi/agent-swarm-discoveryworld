from typing import TYPE_CHECKING

from a4ai_project.agents.agentic.AgentSwarmV2.library import Blackboard, Swarm

if TYPE_CHECKING:
    from a4ai_project.agents.agentic.AgentSwarmV2.discovery_agent import DiscoveryAgent
    from a4ai_project.agents.agentic.AgentSwarmV2.runners.swarm_agent_runner import (
        SwarmAgentRunnerV2,
    )
    from a4ai_project.agents.agentic.AgentSwarmV2.runners.swarm_agent_runner_ui import (
        SwarmAgentRunnerUIV2,
    )

__all__ = [
    "Blackboard",
    "DiscoveryAgent",
    "Swarm",
    "SwarmAgentRunnerUIV2",
    "SwarmAgentRunnerV2",
]


def __getattr__(name: str):
    if name == "DiscoveryAgent":
        from a4ai_project.agents.agentic.AgentSwarmV2.discovery_agent import (
            DiscoveryAgent,
        )

        return DiscoveryAgent
    if name == "SwarmAgentRunnerV2":
        from a4ai_project.agents.agentic.AgentSwarmV2.runners.swarm_agent_runner import (
            SwarmAgentRunnerV2,
        )

        return SwarmAgentRunnerV2
    if name == "SwarmAgentRunnerUIV2":
        from a4ai_project.agents.agentic.AgentSwarmV2.runners.swarm_agent_runner_ui import (
            SwarmAgentRunnerUIV2,
        )

        return SwarmAgentRunnerUIV2
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
