from dataclasses import dataclass
from pathlib import Path
from langchain.chat_models import BaseChatModel
from a4ai_project.agents.AgentsFactory import AgentType

@dataclass
class RunnerConfiguration:    
    agent: AgentType
    scenarioName: str
    difficultyStr: str
    model: BaseChatModel
    seed: int = 0
    numSteps: int = 10
    # exportVideo: bool = False
    threadId: int = 1
    debug: bool = False
    numUserAgents: int = 1
    spawnSeed: int | None = None
    use_skills: bool = False
    learn_skills: bool = False
    skills_dir: str | Path | None = None
    
    
    