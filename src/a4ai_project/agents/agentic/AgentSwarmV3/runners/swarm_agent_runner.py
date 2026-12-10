from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time

from a4ai_project.agents.agentic.AgentSwarm.communication.RouterSystem1 import (
    RouterSystem1,
)
from a4ai_project.agents.agentic.AgentSwarm.environment.environment_manager import (
    EnvironmentManager,
    SharedEnvironment,
)
from a4ai_project.agents.agentic.AgentSwarm.runners.runner_configuration import (
    RunnerConfiguration,
)
from a4ai_project.agents.agentic.AgentSwarmV3.discovery_agent import DiscoveryAgent
from a4ai_project.agents.agentic.AgentSwarmV3.library.blackboard import Blackboard
from a4ai_project.agents.agentic.AgentSwarmV3.library.phase_barrier import PhaseBarrier
from a4ai_project.agents.agentic.AgentSwarmV3.library.swarm import Swarm
from a4ai_project.agents.agentic.AgentSwarmV3.tools.environment_tools import (
    make_world_step_advancer,
)
from a4ai_project.agents.agentic.common.learners.episodic_learner import (
    EpisodicLearner,
)
from a4ai_project.agents.agentic.common.learners.skills_learner import (
    SkillsLearner,
    build_episode_digest,
)
from a4ai_project.ui.board_data_manager import BoardDataManager


@dataclass
class SwarmAgentRunnerV3:
    """Evaluation runner for the Deterministic Auto-Tick Barrier Swarm (v3)."""

    config: RunnerConfiguration
    _env: SharedEnvironment | None = None
    _env_manager: EnvironmentManager | None = None
    _board_data_manager: BoardDataManager | None = None
    agents: list[DiscoveryAgent] | None = None

    def __post_init__(self) -> None:
        print("SwarmAgentRunnerV3 - __post_init__")
        self._env_manager = EnvironmentManager(
            threadId=self.config.threadId,
            scenarioName=self.config.scenarioName,
            difficultyStr=self.config.difficultyStr,
            seed=self.config.seed,
            numUserAgents=self.config.numUserAgents,
            spawnSeed=self.config.spawnSeed,
        )
        self._env = self._env_manager.build()
        self._board_data_manager = BoardDataManager(
            frame_dir=Path(self._env.frame_dir())
        )

    def run(self):
        print(f"Running SwarmV3 agent configuration:\n{self.config}")

        task_description = self._env_manager.get_task_description()
        self.on_task_ready(self.config, task_description)

        step_barrier = PhaseBarrier(
            on_advance=make_world_step_advancer(
                self._env, self._board_data_manager
            )
        )
        storage = Blackboard(
            router=RouterSystem1(),
            turn_barrier=step_barrier,
            db_path=Path(self._env.frame_dir()) / "blackboard.sqlite",
            drop_tables=True,
        )
        swarm = Swarm(storage=storage)
        agents = [
            DiscoveryAgent(
                agent_idx=i,
                uuid=self.get_uuid(self._env, i),
                agent_nickname=f"agent-{i}",
                model=self.config.model,
                environment=self._env,
                max_num_steps=self.config.numSteps,
                step_barrier=step_barrier,
                use_memory=self.config.use_memory,
                memory_dir=self.config.memory_dir,
                enable_compaction=self.config.enable_compaction,
                compaction_trigger_tokens=self.config.compaction_trigger_tokens,
                compaction_keep_messages=self.config.compaction_keep_messages,
            )
            for i in range(self.config.numUserAgents)
        ]
        self.agents = agents

        swarm.join(agents)
        self.on_agents_joined(agents)
        self._env_manager.save_shared_frame()

        start_time = time.time()
        result = swarm.invoke(
            task_description,
            completion_message=self._env_manager.task_score_message,
        )
        delta_time = time.time() - start_time

        self.on_run_finished()

        if self.config.learn_memory:
            base = (
                Path(self.config.memory_dir)
                if self.config.memory_dir is not None
                else None
            )
            scorecard = self._env.task_scorecard()
            digest = build_episode_digest(agents, storage, scorecard)

            reflection = EpisodicLearner(
                model=self.config.model,
                episodic_location=base / "episodic" if base else None,
            ).learn(task_description=task_description, digest=digest)
            logging.info(f"EpisodicLearner reflection: {reflection}")

            response = SkillsLearner(
                model=self.config.model,
                skills_location=base / "skills" if base else None,
            ).learn(digest=digest)
            logging.info(f"SkillsLearner response: {response}")

        return self.build_result(agents, result, delta_time)

    def on_run_finished(self) -> None:
        scorecard = self._env.task_scorecard()
        print("Final scorecard: ")
        print(json.dumps(scorecard, indent=4, sort_keys=True))
        self._board_data_manager.save_task_scorecard(scorecard)
        self._board_data_manager.save_current_step(self._env.step_counter())

    def on_agents_joined(self, agents) -> None:
        self._board_data_manager.save_agents_info(agents)

    def on_task_ready(self, config, task_description) -> None:
        self._board_data_manager.save_task_info(
            scenarioName=config.scenarioName,
            difficultyStr=config.difficultyStr,
            numUserAgents=config.numUserAgents,
            task_description=task_description,
            numSteps=config.numSteps,
        )

    def build_result(self, agents, result, delta_time):
        actions_succeeded = sum(agent.actions_succeeded for agent in agents)
        actions_failed = sum(agent.actions_failed for agent in agents)

        response = {
            **result,
            "actions_succeeded": actions_succeeded,
            "actions_failed": actions_failed,
        }

        steps_taken = self._env.step_counter()
        print(f"Elapsed time: {delta_time} seconds for {steps_taken} steps.")
        steps_per_second = steps_taken / delta_time if delta_time else 0

        final_scorecard = self._env.task_scorecard()
        total_score = final_scorecard[0]["score"]
        task_name = final_scorecard[0]["taskName"]
        final_normalized_score = final_scorecard[0]["scoreNormalized"]
        print(f"Final normalized score for task '{task_name}': {final_normalized_score}")
        print(f"Number of steps: {steps_taken}")

        completed = 1 if final_scorecard[0]["completed"] is True else 0
        completed_successfully = (
            1 if final_scorecard[0]["completedSuccessfully"] is True else 0
        )

        actions_total = actions_succeeded + actions_failed
        actions_success_rate = actions_succeeded / actions_total if actions_total else 0

        return {
            "agentName": "SwarmV3",
            "scenario": self.config.scenarioName,
            "difficulty": self.config.difficultyStr,
            "numStepsLimit": self.config.numSteps,
            "numUserAgents": self.config.numUserAgents,
            "totalScore": total_score,
            "finalNormalizedScore": final_normalized_score,
            "completed": completed,
            "completedSuccessfully": completed_successfully,
            "stepsTaken": steps_taken,
            "actionsSucceeded": actions_succeeded,
            "actionsFailed": actions_failed,
            "actionsSuccessRate": actions_success_rate,
            "totalTimeTaken": delta_time,
            "stepsPerSecond": steps_per_second,
            "response": response,
        }

    @staticmethod
    def get_uuid(environment: SharedEnvironment, agent_idx: int):
        return environment.agent_uuid(agent_idx)
