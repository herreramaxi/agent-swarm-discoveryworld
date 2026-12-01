
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
import time

from discoveryworld import Layer
import pygame
from a4ai_project.agents.AgentsFactory import AgentType, AgentsFactory
from a4ai_project.agents.baselines.base import BaseAgent, StepView
from discoveryworld.DiscoveryWorldAPI import DiscoveryWorldAPI
from langchain_core.language_models.chat_models import BaseChatModel

def reveal_open_dialog(api, agent_idx: int) -> None:
    """Show an open conversation in the observation.

    A JSON USE can start a dialog without filling the UI dialog box. The agent
    is then in dialog, but the observation still says is_in_dialog is false.
    """
    ui = api.ui[agent_idx]
    agent = ui.currentAgent
    if not agent.isInDialog() or ui.dialogToDisplay is not None:
        return
    other = agent.getAgentInDialogWith()
    if other is None or other.dialogTree is None:
        return
    dialog_text, options = other.dialogTree.getCurrentDialog()
    ui.dialogToDisplay = {
        "dialogText": dialog_text,
        "dialogOptions": options,
    }

@dataclass
class AgentRunnerBaselines:

    def runAgent(self, agent: AgentType, scenarioName: str, difficultyStr: str, model: BaseChatModel | None = None, seed: int = 0, numSteps: int = 10, exportVideo: bool = False, threadId: int = 1, debug: bool = False, numUserAgents: int = 1, spawnSeed: int | None = None):
        print("Running agent '" + agent.value + "' on scenario '" + scenarioName + "' with difficulty '" + difficultyStr + "' for " + str(numSteps) + " steps, seed " + str(seed) + ", thread ID " + str(threadId) + ", agents " + str(numUserAgents) + ".")

        api = DiscoveryWorldAPI(threadID=threadId)
        success = api.loadScenario(scenarioName=scenarioName, difficultyStr=difficultyStr, randomSeed=seed, numUserAgents=numUserAgents)
        if success == False:
            print("Error: Could not load scenario '" + scenarioName + "' with difficulty '" + difficultyStr + "'.")
            return None
        if api.numUserAgents != numUserAgents:
            print("Error: '" + scenarioName + "' (" + difficultyStr + ") spawned " + str(api.numUserAgents) + " user agents but " + str(numUserAgents) + " were requested.")
            return None

        agents = self._create_agents(agent, seed, api, numSteps, model)

        if spawnSeed is not None:
            randomize_start_positions(api, spawnSeed)
        save_frames = numUserAgents > 1
        if save_frames:
            save_shared_frame(api)

        startTime = time.time()
        episode = self._run_episode(api, agents, numSteps=numSteps, debug=debug, save_frames=save_frames)
        deltaTime = time.time() - startTime
        stepsTaken = api.world.getStepCounter()
        print("Elapsed time: " + str(deltaTime) + " seconds for " + str(stepsTaken) + " steps.")
        stepsPerSecond = stepsTaken / deltaTime if deltaTime else 0

        finalScorecard = api.getTaskScorecard()
        print("Final scorecard: ")
        print(json.dumps(finalScorecard, indent=4, sort_keys=True))

        taskName = finalScorecard[0]["taskName"]
        finalNormalizedScore = finalScorecard[0]["scoreNormalized"]
        totalScore = finalScorecard[0]["score"]
       

        print("Final normalized score for task '" + taskName + "': " + str(finalNormalizedScore))
        print("Number of steps: " + str(stepsTaken))
        print("Steps per second: " + str(stepsPerSecond))

        if exportVideo == True:
            logFileSuffix = "." + scenarioName + "-" + difficultyStr + "-s" + str(seed) + "-thread" + str(api.THREAD_ID)
            filenameOut = "output_random_agent." + logFileSuffix + ".mp4"
            api.createAgentVideo(agentIdx=agents[0].agent_idx, filenameOut=filenameOut)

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

        api = DiscoveryWorldAPI(threadID=threadId)
        success = api.loadScenario(scenarioName=scenarioName, difficultyStr=difficultyStr, randomSeed=seed, numUserAgents=numUserAgents)
        if success == False:
            print("Error: Could not load scenario '" + scenarioName + "' with difficulty '" + difficultyStr + "'.")
            return None
        if api.numUserAgents != numUserAgents:
            print("Error: '" + scenarioName + "' (" + difficultyStr + ") spawned " + str(api.numUserAgents) + " user agents but " + str(numUserAgents) + " were requested.")
            return None

        task_description = api.world.taskScorer.tasks[0].taskDescription   
        
        player = AgentsFactory.create_agent(
                        agent_type = agent,
                        max_num_steps = numSteps,
                        model = model,
                        agent_idx=0,
                        environment = api,
                        seed=seed    
                    )
        if spawnSeed is not None:
            randomize_start_positions(api, spawnSeed)
            
        startTime = time.time()
        response = player.invoke(task_description)
        deltaTime = time.time() - startTime
        stepsTaken = api.world.getStepCounter()
        print("Elapsed time: " + str(deltaTime) + " seconds for " + str(stepsTaken) + " steps.")
        stepsPerSecond = stepsTaken / deltaTime if deltaTime else 0
        actions_succeeded = response.get("actions_succeeded", 0)
        actions_failed = response.get("actions_failed", 0)
        finalScorecard = api.getTaskScorecard()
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
        
    def _create_agents(self, agent_type: AgentType, seed: int, api: DiscoveryWorldAPI, numSteps: int, model: BaseChatModel | None) -> list[BaseAgent]:
        num_agents = api.numUserAgents
        possible_actions=api.listKnownActions(limited=False)
        teleport_locations=api.listTeleportLocationsDict()
        task_description = api.world.taskScorer.tasks[0].taskDescription
                 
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

    def _run_episode(self, api: DiscoveryWorldAPI, agents: list[BaseAgent], numSteps: int, debug: bool, save_frames: bool) -> dict:
        histories = {agent.agent_idx: [] for agent in agents}
        actions_failed = 0
        actions_succeeded = 0
        for step in range(numSteps):
            if api.areTasksComplete():
                break

            print("\n\n")
            print("-----------------------------------------------------------")
            print("Step " + str(step) + " of " + str(numSteps))
            print("-----------------------------------------------------------")
            print("")
            taskScorecard = api.getTaskScorecard()
            if debug:
                print("Task Scorecard: ")
                print(json.dumps(taskScorecard, indent=4, sort_keys=True))
            else:
                print("Task Score (normalized): " + str(taskScorecard[0]["scoreNormalized"]))

            for agent in agents:
                history = histories[agent.agent_idx]
                reveal_open_dialog(api, agent.agent_idx)
                observation = api.getAgentObservation(agentIdx=agent.agent_idx)                
              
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
                result = api.performAgentAction(agentIdx=agent.agent_idx, actionJSON=action.copy())
                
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

            tick_result = api.tick()
            if not isinstance(tick_result, dict) or not tick_result.get("success"):
                raise RuntimeError(tick_result)
            if save_frames:
                save_shared_frame(api)
        return {  
            "actionsSucceeded": actions_succeeded,
            "actionsFailed": actions_failed
        }



def randomize_start_positions(env: DiscoveryWorldAPI,  spawn_seed: int) -> None:
    """Place each user agent on a distinct passable landmark."""
    world = env.world
    agents = world.getUserAgents()
    occupied = {agent.getWorldLocation() for agent in agents + world.getNPCAgents()}
    landmarks = {}
    for name, location in sorted(world.getTeleportLocations().items()):
        position = (location["gridX"], location["gridY"])
        if position not in occupied and world.isPassable(*position)[0]:
            landmarks.setdefault(position, name)
    if len(landmarks) < len(agents):
        raise ValueError(f"Need {len(agents)} unoccupied landmarks, found {len(landmarks)}.")

    positions = Random(spawn_seed).sample(list(landmarks), len(agents))
    for agent_idx, (agent, (x, y)) in enumerate(zip(agents, positions)):
        world.removeObject(agent)
        world.addObject(x, y, Layer.AGENT, agent)
        print(f"Agent {agent_idx} spawn: {landmarks[(x, y)]} at ({x}, {y})")


def save_shared_frame(env: DiscoveryWorldAPI,) -> Path:
    """Save the whole map with each user agent's index drawn on its tile."""
    world = env.world
    tile_size = 32
    surface = pygame.Surface((world.sizeX * tile_size, world.sizeY * tile_size))
    world.renderViewport(surface, 0, 0, world.sizeX, world.sizeY, 0, 0)

    ids_by_tile = defaultdict(list)
    for agent_idx, agent in enumerate(world.getUserAgents()):
        ids_by_tile[agent.getWorldLocation()].append(str(agent_idx))
    font = pygame.font.Font(None, 20)
    for (x, y), agent_ids in ids_by_tile.items():
        tile = pygame.Rect(x * tile_size, y * tile_size, tile_size, tile_size)
        pygame.draw.rect(surface, (255, 223, 94), tile, width=2)
        label = font.render("/".join(agent_ids), True, (255, 223, 94), (25, 25, 25))
        label_rect = label.get_rect(midbottom=tile.midtop if y else tile.midbottom)
        surface.blit(label, label_rect.clamp(surface.get_rect()))

    path = Path(env.FRAME_DIR) / f"shared_world_frame_{world.getStepCounter():04d}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surface, str(path))
    return path
