from dataclasses import dataclass

from a4ai_project.agents.agentic.AgentSwarm.run_status_api import RunStatusAPI
from a4ai_project.agents.agentic.AgentSwarm.runners.swarm_agent_runner import SwarmAgentRuuner

@dataclass
class SwarnAgentRunnerUI(SwarmAgentRuuner):
    """Same traces as evaluation, plus the status API for the live monitor."""

    def __post_init__(self):
        super().__post_init__()
        print("AgentRunnerUI - __post_init__")
        self._status_api = RunStatusAPI(env=self._env, board_data_manager=self._board_data_manager)
        self._status_api.start()

    def on_run_finished(self):
        super().on_run_finished()
        self._status_api.stop()
