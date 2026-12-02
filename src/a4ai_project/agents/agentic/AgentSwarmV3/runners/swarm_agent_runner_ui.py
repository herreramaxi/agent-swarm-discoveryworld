from dataclasses import dataclass

from a4ai_project.agents.agentic.AgentSwarm.run_status_api import RunStatusAPI
from a4ai_project.agents.agentic.AgentSwarmV3.runners.swarm_agent_runner import (
    SwarmAgentRunnerV3,
)


@dataclass
class SwarmAgentRunnerUIV3(SwarmAgentRunnerV3):
    """Evaluation runner for SwarmV3 plus live RunStatusAPI for the UI monitor."""

    def __post_init__(self) -> None:
        super().__post_init__()
        print("SwarmAgentRunnerUIV3 - __post_init__")
        self._status_api = RunStatusAPI(
            env=self._env, board_data_manager=self._board_data_manager
        )
        self._status_api.start()

    def on_run_finished(self) -> None:
        super().on_run_finished()
        self._status_api.stop()
