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
    threadId: int = 1
    debug: bool = False
    numUserAgents: int = 1
    spawnSeed: int | None = None
    use_memory: bool = False
    learn_memory: bool = False
    memory_dir: str | Path | None = None
    enable_compaction: bool = False
    compaction_trigger_tokens: int = 28_000
    compaction_keep_messages: int = 10
