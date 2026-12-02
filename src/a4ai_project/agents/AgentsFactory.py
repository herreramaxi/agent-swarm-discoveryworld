from dataclasses import dataclass
from enum import Enum
from a4ai_project.agents.agentic.AgentSwarm.environment.environment_manager import SharedEnvironment
from langchain_core.language_models.chat_models import BaseChatModel
from a4ai_project.agents.agentic.AgentSwarm.swarm_agent_harness import SwarmAgentHarness
from a4ai_project.agents.agentic.AgenticPlayer.agentic_player import AgenticPlayer
from a4ai_project.agents.baselines.base import BaseAgent
from a4ai_project.agents.baselines.RandomAgent import RandomAgent
from a4ai_project.agents.baselines.SingleLLMAgent import SingleLLMAgent
from a4ai_project.agents.baselines.SingleLLMAgentDelta import SingleLLMAgentDelta

class AgentType(str, Enum):
    Random = "Random"
    LLMAgent = "LLMAgent"
    LLMAgentDelta = "LLMAgentDelta"
    LLMAgentCompact = "LLMAgentCompact"
    LLMAgentMultiTurn = "LLMAgentMultiTurn"
    AgenticPlayer = "AgenticPlayer"
    BlackboardAgenticPlayer = "BlackboardAgenticPlayer"
    BlackboardAgenticPlayerV2 = "BlackboardAgenticPlayerV2"
    BlackboardAgenticPlayerV3 = "BlackboardAgenticPlayerV3"

@dataclass(frozen=True)
class AgentConfiguration:
    agent_type: AgentType

class AgentsFactory:
    @staticmethod
    def create_agent(
        agent_type: AgentType,
        max_num_steps: int,
        model: BaseChatModel | None = None,
        agent_idx: int = 0,        
        agent_nickname:str |None =None,
        seed: int | None = None,
        task_description: str = None,
        possible_actions: dict = None,
        teleport_locations :dict = None,    
         
        environment: SharedEnvironment | None  = None) -> BaseAgent:
        
        if agent_type is AgentType.Random:
            return RandomAgent(agent_idx=agent_idx,  
                               possible_actions=possible_actions,
                               teleport_locations=teleport_locations,
                               seed=seed)
            
        if model is None:
            raise ValueError(f"{agent_type.value} requires a configured model.")
               
        if agent_type in (AgentType.LLMAgent, AgentType.LLMAgentCompact, AgentType.LLMAgentMultiTurn):
            return SingleLLMAgent(
                agent_idx=agent_idx,
                model = model,
                task_description=task_description,
                possible_actions=possible_actions,
                teleport_locations=teleport_locations,
                compact_prompt=agent_type is not AgentType.LLMAgent,              
                # multi_turn_prompt=agent_type is AgentType.LLMAgentMultiTurn,
            )
        if agent_type is AgentType.LLMAgentDelta:
            return SingleLLMAgentDelta(agent_idx=agent_idx,  model = model, task_description = task_description, possible_actions= possible_actions, teleport_locations= teleport_locations)        
        
        if agent_type is AgentType.AgenticPlayer:
           return  AgenticPlayer(agent_idx=agent_idx, model = model,environment=environment, max_num_steps = max_num_steps)
       
        if agent_type is AgentType.BlackboardAgenticPlayer:
            return  SwarmAgentHarness(agent_idx=agent_idx, agent_nickname= agent_nickname, model = model,environment=environment, max_num_steps = max_num_steps)

        raise ValueError(f"Unsupported agent type: {agent_type!r}")
