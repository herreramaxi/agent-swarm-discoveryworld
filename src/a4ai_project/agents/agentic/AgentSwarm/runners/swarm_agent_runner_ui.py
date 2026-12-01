from dataclasses import dataclass
import json
from pathlib import Path

from a4ai_project.agents.agentic.AgentSwarm.runners.swarm_agent_runner import SwarmAgentRuuner
from a4ai_project.ui.board_data_manager import BoardDataManager

@dataclass
class SwarnAgentRunnerUI(SwarmAgentRuuner):
    _board_data_manager : BoardDataManager | None = None
    
    def __post_init__(self):
        super().__post_init__()
        print("AgentRunnerUI - __post_init__")
        
        self._board_data_manager =  BoardDataManager(frame_dir = Path(self._env.FRAME_DIR))
         
    def on_task_ready(self, config, task_description):
        self._board_data_manager.save_task_info(
            scenarioName = config.scenarioName,
            difficultyStr=config.difficultyStr,
            numUserAgents=config.numUserAgents,
            task_description =task_description
            )
        
    def on_agents_joined(self,agents):
        self._board_data_manager.save_agents_info(agents)
    
    def on_run_finished(self):
        print("Final scorecard: ")
        scorecard = self._env.getTaskScorecard()
        print(json.dumps(scorecard, indent=4, sort_keys=True))

        self._board_data_manager.save_task_scorecard(scorecard)
