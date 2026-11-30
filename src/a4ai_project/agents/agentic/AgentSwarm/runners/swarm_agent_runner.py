from abc import ABC, abstractmethod
from dataclasses import dataclass
import time

from discoveryworld.DiscoveryWorldAPI import DiscoveryWorldAPI

from a4ai_project.agents.agentic.AgentSwarm.discovery_agent import DiscoveryAgent
from a4ai_project.agents.agentic.AgentSwarm.swarm import Swarm
from a4ai_project.agents.agentic.AgentSwarm.environment.environment_manager import EnvironmentManager
from a4ai_project.agents.agentic.AgentSwarm.runners.runner_configuration import RunnerConfiguration

@dataclass
class SwarmAgentRuuner(ABC):
    config : RunnerConfiguration
    _env : DiscoveryWorldAPI | None = None
    _env_manager: EnvironmentManager | None = None
    
    def __post_init__(self):
        print("BlackBoardAgentRuuner - __post_init__")
        self._env_manager = EnvironmentManager(threadId=self.config.threadId,
                                scenarioName=self.config.scenarioName,
                                difficultyStr=self.config.difficultyStr,
                                seed=self.config.seed, 
                                numUserAgents=self.config.numUserAgents,
                                spawnSeed=self.config.spawnSeed)
        self._env = self._env_manager.build()
        #TODO: need to show in the UI the score and completion cards
    #if episode is complete , need to inform agents, so they can complete smoothly and we can analyze blackboard to learn and produce episodic memory                      

    def run(self):
        print(f"Running agent configuration: \n{self.config}")

        task_description =  self._env_manager.get_task_description()
                    
        self.on_task_ready(self.config, task_description)
        
        swarm = Swarm()   
        agents =[
                    DiscoveryAgent(agent_idx = i,
                                    uuid= self.get_uuid(self._env, i),
                                    agent_nickname= f"agent-{i}",
                                    model = self.config.model,
                                    environment=self._env,
                                    max_num_steps=self.config.numSteps                                                                                                      
                    ) for i in  range(self.config.numUserAgents)
            ]         
                                    
        swarm.join(agents)                

        self.on_agents_joined(agents)    
                                        
        startTime = time.time() 
        result = swarm.invoke(task_description)               
        deltaTime = time.time() - startTime
           
        self.on_run_finished()

        return self.build_result(agents, result, deltaTime)

    @abstractmethod
    def on_run_finished(self):
        pass

    @abstractmethod
    def on_agents_joined(self, agents):
        pass
    
    @abstractmethod
    def on_task_ready(self, config, task_description):
       pass

    def build_result(self, agents, result, deltaTime):
        actions_succeeded = sum(agent.actions_succeeded for agent in agents)
        actions_failed = sum(agent.actions_failed for agent in agents)   
                                    
        response = {
            **result,
            # **result.model_dump(),
            "actions_succeeded": actions_succeeded,
            "actions_failed": actions_failed,
        }                    
        
        stepsTaken = self._env.world.getStepCounter()
        print("Elapsed time: " + str(deltaTime) + " seconds for " + str(stepsTaken) + " steps.")
        stepsPerSecond = stepsTaken / deltaTime if deltaTime else 0
        actions_succeeded = response.get("actions_succeeded", 0)
        actions_failed = response.get("actions_failed", 0)
        
        finalScorecard = self._env.getTaskScorecard()                
        totalScore = finalScorecard[0]["score"]
        taskName = finalScorecard[0]["taskName"]
        finalNormalizedScore = finalScorecard[0]["scoreNormalized"]
        print("Final normalized score for task '" + taskName + "': " + str(finalNormalizedScore))
        print("Number of steps: " + str(stepsTaken))       

        completed = 0
        if finalScorecard[0]["completed"] == True:
            completed = 1
        completedSuccessfully = 0
        if finalScorecard[0]["completedSuccessfully"] == True:
            completedSuccessfully = 1

        actions_total = actions_succeeded + actions_failed
        actions_success_rate = actions_succeeded / actions_total if actions_total else 0

        return {
            "agentName": "Swarm",
            "scenario": self.config.scenarioName,
            "difficulty": self.config.difficultyStr,
            "numStepsLimit": self.config.numSteps,
            "numUserAgents": self.config.numUserAgents,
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
        
    @staticmethod
    def get_uuid(environment: DiscoveryWorldAPI, agent_idx: int):
        environment.ui[agent_idx]
        agent_ui = environment.ui[agent_idx]
        current_Agent = agent_ui.currentAgent
        return current_Agent.uuid
