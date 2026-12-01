from dataclasses import dataclass, field
from queue import Empty, Queue

from a4ai_project.agents.agentic.AgentSwarm.communication.blackboard import Blackboard, BoardMessage
from a4ai_project.agents.agentic.AgentSwarm.discovery_agent import SwarmAgentBase
from a4ai_project.agents.shared_model import FinishEpisode

STOP = object()
DEFAULT_WAIT_SECONDS = 5
MAX_WAIT_SECONDS = 15

@dataclass
class SwarmAgentHarness:
    agent: SwarmAgentBase | None = None
    queue: Queue | None = None
    inbox_timeout: float = DEFAULT_WAIT_SECONDS
    blackboard: Blackboard | None = field(default=None, init=False, repr=False)

    def subscribe(self, blackboard: Blackboard):
        self.blackboard = blackboard
        self.queue = blackboard.subscribe(self.agent)

    def invoke(self) -> dict | None:
        while True:
            message = self._next_message()
            if message is STOP:
                return None

            response = self.agent.invoke(self._prompt_for(message), blackboard=self.blackboard)
            print(f"invoke_agent: {response}")
            structured = response["structured_response"]

            if isinstance(structured, FinishEpisode):
                return response
            self._adjust_wait_timeout(response)

    def _next_message(self) -> BoardMessage | object | None:
        try:
            message = self.queue.get(timeout=self.inbox_timeout)
        except Empty:
            return None

        self.queue.task_done()
        if message is STOP or isinstance(message, BoardMessage):
            return message
        raise TypeError(f"Unexpected inbox item: {type(message).__name__}")

    def _prompt_for(self, message: BoardMessage | None) -> str:
        if message is None:
            return (
                f"No blackboard message arrived in the last {self.inbox_timeout:g} seconds. "
                "Decide what to do next."
            )
        return (
            f"Blackboard message received => author: {message.author}, "
            f"body: {message.body}, created_at: {message.created_at}"
        )

    def _adjust_wait_timeout(self, response: dict) -> None:
        if self.blackboard is not None and len(self.blackboard.list_clients()) <= 1:
            self.inbox_timeout = 0
            return
        requested = getattr(response["structured_response"], "wait_seconds", None)
        if requested is None:
            self.inbox_timeout = DEFAULT_WAIT_SECONDS
            return
        self.inbox_timeout = min(max(float(requested), 0), MAX_WAIT_SECONDS)
