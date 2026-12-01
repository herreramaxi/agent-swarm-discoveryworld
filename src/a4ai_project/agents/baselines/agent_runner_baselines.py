
from dataclasses import dataclass
import json
from pathlib import Path
import time

from a4ai_project.agents.AgentsFactory import AgentType, AgentsFactory
from a4ai_project.agents.agentic.AgentSwarm.environment.environment_manager import EnvironmentManager, SharedEnvironment
from a4ai_project.agents.baselines.base import BaseAgent, StepView
from a4ai_project.ui.board_data_manager import BoardDataManager
from langchain_core.language_models.chat_models import BaseChatModel

@dataclass
class AgentRunnerBaselines:

    def runAgent(self, agent: AgentType, scenarioName: str, difficultyStr: str, model: BaseChatModel | None = None, seed: int = 0, numSteps: int = 10, exportVideo: bool = False, threadId: int = 1, debug: bool = False, numUserAgents: int = 1, spawnSeed: int | None = None):
        print("Running agent '" + agent.value + "' on scenario '" + scenarioName + "' with difficulty '" + difficultyStr + "' for " + str(numSteps) + " steps, seed " + str(seed) + ", thread ID " + str(threadId) + ", agents " + str(numUserAgents) + ".")

        env = self._build_environment(scenarioName, difficultyStr, seed, threadId, numUserAgents, spawnSeed)
        agents = self._create_agents(agent, seed, env, numSteps, model)
        board = self._begin_monitor(env, scenarioName, difficultyStr, numSteps)

        startTime = time.time()
        episode = self._run_episode(env, agents, numSteps=numSteps, debug=debug, board=board)
        deltaTime = time.time() - startTime
        stepsTaken = env.step_counter()
        print("Elapsed time: " + str(deltaTime) + " seconds for " + str(stepsTaken) + " steps.")
        stepsPerSecond = stepsTaken / deltaTime if deltaTime else 0

        finalScorecard = env.task_scorecard()
        self._finish_monitor(board, env)
        print("Final scorecard: ")
        print(json.dumps(finalScorecard, indent=4, sort_keys=True))

        taskName = finalScorecard[0]["taskName"]
        finalNormalizedScore = finalScorecard[0]["scoreNormalized"]
        totalScore = finalScorecard[0]["score"]
       

        print("Final normalized score for task '" + taskName + "': " + str(finalNormalizedScore))
        print("Number of steps: " + str(stepsTaken))
        print("Steps per second: " + str(stepsPerSecond))

        if exportVideo == True:
            logFileSuffix = "." + scenarioName + "-" + difficultyStr + "-s" + str(seed) + "-thread" + str(threadId)
            filenameOut = "output_random_agent." + logFileSuffix + ".mp4"
            env.create_agent_video(agents[0].agent_idx, filenameOut)

        completed = 0
        if finalScorecard[0]["completed"] == True:
            completed = 1
        completedSuccessfully = 0
        if finalScorecard[0]["completedSuccessfully"] == True:
            completedSuccessfully = 1

        actionsSuccessRate = episode["actionsSucceeded"]/ ( episode["actionsSucceeded"] + episode["actionsFailed"])
        
        return {
            "agentName": agent.value,
            "scenario": scenarioName,
            "difficulty": difficultyStr,
            "numStepsLimit": numSteps,
            "numUserAgents": numUserAgents,
            "totalScore": totalScore,
            "finalNormalizedScore": finalNormalizedScore,
            "completed": completed,
            "completedSuccessfully": completedSuccessfully,
            "stepsTaken": stepsTaken,
            "actionsSucceeded": episode["actionsSucceeded"],
            "actionsFailed": episode["actionsFailed"],
            "actionsSuccessRate":actionsSuccessRate,
            "totalTimeTaken": deltaTime,
            "stepsPerSecond": stepsPerSecond,
        }

    def runAgent_Agentic(self, agent: AgentType, scenarioName: str, difficultyStr: str, model: BaseChatModel, seed: int = 0, numSteps: int = 10, exportVideo: bool = False, threadId: int = 1, debug: bool = False, numUserAgents: int = 1, spawnSeed: int | None = None):
        print("Running agent '" + agent.value + "' on scenario '" + scenarioName + "' with difficulty '" + difficultyStr + "' for " + str(numSteps) + " steps, seed " + str(seed) + ", thread ID " + str(threadId) + ", agents " + str(numUserAgents) + ".")

        env = self._build_environment(scenarioName, difficultyStr, seed, threadId, numUserAgents, spawnSeed)
        task_description = env.task_description()
        
        player = AgentsFactory.create_agent(
                        agent_type = agent,
                        max_num_steps = numSteps,
                        model = model,
                        agent_idx=0,
                        environment = env,
                        seed=seed    
                    )
        board = self._begin_monitor(env, scenarioName, difficultyStr, numSteps)

        startTime = time.time()
        response = player.invoke(task_description)
        deltaTime = time.time() - startTime
        stepsTaken = env.step_counter()
        print("Elapsed time: " + str(deltaTime) + " seconds for " + str(stepsTaken) + " steps.")
        stepsPerSecond = stepsTaken / deltaTime if deltaTime else 0
        actions_succeeded = response.get("actions_succeeded", 0)
        actions_failed = response.get("actions_failed", 0)
        finalScorecard = env.task_scorecard()
        self._finish_monitor(board, env)
        print("Final scorecard: ")
        print(json.dumps(finalScorecard, indent=4, sort_keys=True))

        taskName = finalScorecard[0]["taskName"]
        finalNormalizedScore = finalScorecard[0]["scoreNormalized"]
        totalScore = finalScorecard[0]["score"]
       

        print("Final normalized score for task '" + taskName + "': " + str(finalNormalizedScore))
        print("Number of steps: " + str(stepsTaken))
        # print("Steps per second: " + str(stepsPerSecond))

        # if exportVideo == True:
        #     logFileSuffix = "." + scenarioName + "-" + difficultyStr + "-s" + str(seed) + "-thread" + str(api.THREAD_ID)
        #     filenameOut = "output_random_agent." + logFileSuffix + ".mp4"
        #     api.createAgentVideo(agentIdx=agents[0].agent_idx, filenameOut=filenameOut)

        completed = 0
        if finalScorecard[0]["completed"] == True:
            completed = 1
        completedSuccessfully = 0
        if finalScorecard[0]["completedSuccessfully"] == True:
            completedSuccessfully = 1

        actions_total = actions_succeeded + actions_failed
        actions_success_rate = actions_succeeded / actions_total if actions_total else 0

        return {
            "agentName": agent.value,
            "scenario": scenarioName,
            "difficulty": difficultyStr,
            "numStepsLimit": numSteps,
            "numUserAgents": numUserAgents,
            "totalScore": totalScore,
            "finalNormalizedScore": finalNormalizedScore,
            "completed": completed,
            "completedSuccessfully": completedSuccessfully,
            "stepsTaken": stepsTaken,
            "actionsSucceeded": actions_succeeded,
            "actionsFailed": actions_failed,
            "actionsSuccessRate": actions_success_rate,
            "totalTimeTaken": deltaTime,
            "stepsPerSecond": stepsPerSecond,
            "response": response
        }
        
    def _build_environment(self, scenario_name: str, difficulty: str, seed: int, thread_id: int, num_user_agents: int, spawn_seed: int | None) -> SharedEnvironment:
        return EnvironmentManager(
            threadId=thread_id,
            scenarioName=scenario_name,
            difficultyStr=difficulty,
            seed=seed,
            numUserAgents=num_user_agents,
            spawnSeed=spawn_seed,
        ).build()

    def _create_agents(self, agent_type: AgentType, seed: int, env: SharedEnvironment, numSteps: int, model: BaseChatModel | None) -> list[BaseAgent]:
        num_agents = env.num_user_agents()
        possible_actions=env.list_known_actions()
        teleport_locations=env.list_teleport_locations()
        task_description = env.task_description()
                 
        return [
            AgentsFactory.create_agent(
                agent_type,
                agent_idx=agent_idx,
                agent_nickname = f"agent-{agent_idx}",
                seed=seed + agent_idx,          
                task_description = task_description,
                possible_actions = possible_actions,
                teleport_locations = teleport_locations,
                max_num_steps = numSteps,
                model = model
            )
            for agent_idx in range(num_agents)
        ]

    def _begin_monitor(self, env: SharedEnvironment, scenario_name: str, difficulty: str, num_steps: int) -> BoardDataManager:
        """Record the new episode. The thread folder was cleared before the scenario loaded."""
        board = BoardDataManager(frame_dir=Path(env.frame_dir()))
        task = env.task_description()
        board.save_task_info(scenario_name, difficulty, env.num_user_agents(), task, num_steps)
        board.save_agents_info([
            _MonitorAgent(
                agent_idx=agent_idx,
                agent_nickname=f"agent-{agent_idx}",
                uuid=env.agent_uuid(agent_idx),
            )
            for agent_idx in range(env.num_user_agents())
        ])
        env.save_shared_frame()
        board.save_current_step(env.step_counter())
        return board

    def _finish_monitor(self, board: BoardDataManager, env: SharedEnvironment) -> None:
        board.save_task_scorecard(env.task_scorecard())
        board.save_current_step(env.step_counter())

    def _run_episode(self, env: SharedEnvironment, agents: list[BaseAgent], numSteps: int, debug: bool, board: BoardDataManager) -> dict:
        histories = {agent.agent_idx: [] for agent in agents}
        actions_failed = 0
        actions_succeeded = 0
        for step in range(numSteps):
            if env.tasks_complete():
                break

            print("\n\n")
            print("-----------------------------------------------------------")
            print("Step " + str(step) + " of " + str(numSteps))
            print("-----------------------------------------------------------")
            print("")
            taskScorecard = env.task_scorecard()
            if debug:
                print("Task Scorecard: ")
                print(json.dumps(taskScorecard, indent=4, sort_keys=True))
            else:
                print("Task Score (normalized): " + str(taskScorecard[0]["scoreNormalized"]))

            for agent in agents:
                history = histories[agent.agent_idx]
                observation = env.get_observation(agent.agent_idx)                
              
                # with open(f"observation-{step}.json", "w") as f:
                #     json.dump(observation, f, indent=4, sort_keys=True)
                    
                # with open(f"history-{step}.json", "w") as f:
                #     json.dump(history, f, indent=4, sort_keys=True)                    
                        
                if observation.get("errors"):
                    raise RuntimeError(observation["errors"])
                if debug:
                    print(json.dumps(observation, indent=4, sort_keys=True))

                view = StepView(
                    observation=observation,                    
                    history=history,
                )
                
                action = agent.choose_action(view)
                result = env.perform_action(agent.agent_idx, action.copy())
                
                if result.get("success") is True:
                    actions_succeeded += 1
                else:
                    actions_failed += 1
                    
                # observation = api.getAgentObservation(agentIdx=agent.agent_idx)
                # if observation.get("errors"):
                #     raise RuntimeError(observation["errors"])

                # message = observation["ui"].get("lastActionMessage", "")
                history.append({
                    "step": step,
                    "action": action,
                    "result": result,
                    # "message": message,
                    # "location": observation["ui"]["agentLocation"],
                    # "inventory": observation["ui"]["inventoryObjects"],
                })
                
                # with open(f"history-post-action-{step}.json", "w") as f:
                #     json.dump(history[-1], f, indent=4, sort_keys=True)                   
                                    
                print("Agent " + str(agent.agent_idx) + ", round " + str(step) + ": " + json.dumps(action))
                # print("Success: " + str(result.get("success") if isinstance(result, dict) else result) + " | " + message)
                print("Success: " + str(result.get("success") if isinstance(result, dict) else result))

            tick_result = env.tick()
            if not isinstance(tick_result, dict) or not tick_result.get("success"):
                raise RuntimeError(tick_result)
            env.save_shared_frame()
            board.save_current_step(env.step_counter())
        return {  
            "actionsSucceeded": actions_succeeded,
            "actionsFailed": actions_failed
        }



@dataclass
class _MonitorAgent:
    agent_idx: int
    agent_nickname: str
    uuid: int

