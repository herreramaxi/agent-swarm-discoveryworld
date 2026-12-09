from collections.abc import Callable
from concurrent.futures import as_completed
from dataclasses import dataclass, field
from typing import Any

from langsmith.utils import ContextThreadPoolExecutor

from a4ai_project.agents.agentic.AgentSwarmV3.library.blackboard import Blackboard
from a4ai_project.agents.agentic.AgentSwarmV3.library.swarm_agent_harness import (
    SwarmAgentBase,
    SwarmAgentHarness,
)


@dataclass
class Swarm:
    """Domain-agnostic concurrent runner for Blackboard-connected ReAct agents."""

    storage: Blackboard
    _swarm_members: list[SwarmAgentHarness] = field(default_factory=list)

    def join(self, agents: SwarmAgentBase | list[SwarmAgentBase]) -> None:
        if not isinstance(agents, list):
            agents = [agents]
        for agent in agents:
            swarm_member = SwarmAgentHarness(agent=agent)
            swarm_member.subscribe(self.storage)
            self._swarm_members.append(swarm_member)

    def invoke(
        self, task: str, completion_message: Callable[[], str] | None = None
    ) -> dict[str, Any]:
        finished: Any = None
        finished_by: str | None = None

        self.storage.broadcast_message("system", task, deliver_to_inboxes=False)

        with ContextThreadPoolExecutor(max_workers=len(self._swarm_members)) as pool:
            try:
                futures = {
                    pool.submit(harness.invoke, task): harness
                    for harness in self._swarm_members
                }

                for future in as_completed(futures):
                    outcome = future.result()
                    if not isinstance(outcome, dict):
                        continue
                    structured = outcome.get("structured_response")
                    if finished is None and structured is not None:
                        finished = structured
                        harness = futures[future]
                        if harness.agent is not None:
                            finished_by = harness.agent.agent_nickname

                        notice = (
                            completion_message()
                            if completion_message
                            else "Task completed."
                        )
                        self.storage.broadcast_message(
                            "system", notice, deliver_to_inboxes=False
                        )
                        self.storage.stop()
            except BaseException:
                self.storage.stop()
                raise
            finally:
                self.storage.stop()

        if finished is None:
            raise RuntimeError("All harnesses exited without a structured completion.")
        
        payload = (
            finished.model_dump()
            if hasattr(finished, "model_dump")
            else {"result": finished}
        )
        if finished_by is not None:
            payload.setdefault("finished_by", finished_by)
        return payload
