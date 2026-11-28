import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from queue import Empty, Queue
from time import perf_counter
from typing import Any
from discoveryworld import DiscoveryWorldAPI
from langsmith import BaseModel
from a4ai_project.agents.agentic.BlackboardAgenticPlayer import BlackboardAgenticPlayer
from a4ai_project.agents.shared_model import FinishEpisode
from a4ai_project.communication.blackboard import Blackboard, BoardMessage

STOP = object()  # The runner imports this same object.

@dataclass
class AgentHarness:    
    agent_idx: int
    agent_nickname: str
    model: BaseModel
    environment: DiscoveryWorldAPI     
    max_num_steps: int 
    agent: BlackboardAgenticPlayer | None = None
    blackboard: Blackboard|None = None
    uuid: int = 0
    queue: Queue | None = None
    invocation_trace: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)
    
    def __post_init__(self):
        self.agent = BlackboardAgenticPlayer(agent_idx = self.agent_idx,
                                        uuid=self.uuid,
                                        agent_nickname= self.agent_nickname,
                                        model = self.model,
                                        environment=self.environment,
                                        max_num_steps=self.max_num_steps,
                                        blackboard = self.blackboard                                                                                 
                                        )
        self.uuid = self.agent.uuid
        self._save_identity()
        self.queue = self.blackboard.subscribe(self.agent)

    def _save_identity(self) -> None:
        """Write this agent's name, index, and uuid beside its frames."""
        frame_dir = getattr(self.environment, "FRAME_DIR", None)
        if not frame_dir:
            return
        path = Path(frame_dir) / "agents.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            agents = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        except json.JSONDecodeError:
            agents = []
        if not isinstance(agents, list):
            agents = []
        world_agent = self.environment.ui[self.agent_idx].currentAgent
        record = {
            "idx": self.agent_idx,
            "name": getattr(world_agent, "name", None),
            "nickname": self.agent_nickname,
            "uuid": self.uuid,
        }
        agents = [agent for agent in agents if agent.get("idx") != self.agent_idx]
        agents.append(record)
        agents.sort(key=lambda agent: agent["idx"])
        path.write_text(json.dumps(agents), encoding="utf-8")
    
    def invoke(self) -> dict | None:
        timeout=30
        while True:
            try:
                message = self.queue.get(timeout=timeout)
            except Empty:
                response, finished = self.invoke_agent(f"No blackboard message arrived in the last {timeout} seconds. Decide what to do next.")
                if finished:
                    return response
                continue

            try:
                if message is STOP:
                    return None

                if not isinstance(message, BoardMessage):
                    raise TypeError(f"Unexpected inbox item: {type(message).__name__}")

                response, finished = self.invoke_agent(
                    f"Blackboard message received => author: {message.author}, body: {message.body}, created_at: {message.created_at}",
                    message_id=message.id,
                )
                if finished:
                    return response
            finally:
                self.queue.task_done()
                     
    def invoke_agent(self, message: str, *, message_id: int | None = None):
        started_at = datetime.now(UTC)
        start = perf_counter()
        outcome = "error"
        try:
            response = self.agent.invoke(message)
            structured_response = response["structured_response"]
            outcome = type(structured_response).__name__
        finally:
            record = {
                "agent": self.agent_nickname,
                "trigger": "timeout" if message_id is None else "message",
                "message_id": message_id,
                "started_at": started_at.isoformat(),
                "ended_at": datetime.now(UTC).isoformat(),
                "duration_seconds": perf_counter() - start,
                "outcome": outcome,
            }
            self.invocation_trace.append(record)
            print(f"Harness invocation: {json.dumps(record)}", flush=True)

        print(f"invoke_agent: {response}")
        return response, isinstance(structured_response, FinishEpisode)
        
