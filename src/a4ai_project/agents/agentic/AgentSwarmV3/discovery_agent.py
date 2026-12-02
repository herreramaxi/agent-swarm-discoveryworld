from dataclasses import dataclass, field
import operator
from typing import Annotated, Any, NotRequired

from langchain.agents import AgentState, create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.messages import HumanMessage
from langsmith import BaseModel

from a4ai_project.agents.agentic.AgentSwarm.environment.environment_manager import (
    SharedEnvironment,
)
from a4ai_project.agents.agentic.AgentSwarmV3.agent_swarm_context import (
    AgentSwarmContext,
)
from a4ai_project.agents.agentic.AgentSwarmV3.library.blackboard import Blackboard
from a4ai_project.agents.agentic.AgentSwarmV3.library.phase_barrier import PhaseBarrier
from a4ai_project.agents.agentic.AgentSwarmV3.library.swarm_agent_harness import (
    SwarmAgentBase,
)
from a4ai_project.agents.agentic.AgentSwarmV3.library.swarm_middleware import (
    build_swarm_middleware,
)
from a4ai_project.agents.agentic.AgentSwarmV3.library.tools.blackboard_tools import (
    list_online_agents,
    post_message_in_blackboard,
    read_recent_messages_from_blackboard,
    wait_for_message,
)
from a4ai_project.agents.agentic.AgentSwarmV3.tools.environment_tools import (
    get_observation,
    list_available_actions,
    list_teleport_locations_available,
    make_world_step_advancer,
    perform_action_in_environment,
)
from a4ai_project.agents.shared_model import FinishEpisode


class PlayerState(AgentState):
    actions_succeeded: NotRequired[Annotated[int, operator.add]]
    actions_failed: NotRequired[Annotated[int, operator.add]]


@dataclass
class DiscoveryAgent(SwarmAgentBase):
    agent_idx: int
    agent_nickname: str
    model: BaseModel
    environment: SharedEnvironment
    max_num_steps: int
    step_barrier: PhaseBarrier | None = None
    agent: Any | None = None
    message_history: list[Any] = field(default_factory=list)
    uuid: int = 0
    actions_succeeded: int = 0
    actions_failed: int = 0

    def __post_init__(self) -> None:
        self.uuid = self.environment.agent_uuid(self.agent_idx)

        self.agent = create_agent(
            model=self.model,
            context_schema=AgentSwarmContext,
            state_schema=PlayerState,
            tools=[
                list_available_actions,
                list_teleport_locations_available,
                get_observation,
                perform_action_in_environment,
                post_message_in_blackboard,
                read_recent_messages_from_blackboard,
                list_online_agents,
                wait_for_message,
            ],
            middleware=build_swarm_middleware(),
            system_prompt=self._get_system_prompt(),
            response_format=ToolStrategy(FinishEpisode),
        )

    def invoke(
        self, input: str, blackboard: Blackboard | None = None
    ) -> dict[str, Any]:
        barrier = self.step_barrier
        if barrier is None and blackboard is not None:
            barrier = blackboard.turn_barrier
        if barrier is None:
            barrier = PhaseBarrier(
                participants=[self.agent_nickname],
                on_advance=make_world_step_advancer(self.environment),
            )

        context = AgentSwarmContext(
            agent_idx=self.agent_idx,
            agent_nickname=self.agent_nickname,
            environment=self.environment,
            step_barrier=barrier,
            max_num_steps=self.max_num_steps,
            blackboard=blackboard,
        )
        human_message = HumanMessage(input)
        self.message_history.append(human_message)

        response = self.agent.invoke(
            {"messages": list(self.message_history)},
            context=context,
        )
        self.message_history = list(response["messages"])
        self.actions_succeeded += int(response.get("actions_succeeded") or 0)
        self.actions_failed += int(response.get("actions_failed") or 0)

        return response

    def _get_system_prompt(self) -> str:
        return f"""You are DiscoveryWorld agent @{self.agent_nickname} (agent_idx={self.agent_idx}, uuid={self.uuid}).
Accomplish the task accurately in as few world steps as possible, collaborating with any teammates online.

## Execution Rules
- Step limit: stop and call `FinishEpisode(reason="cannot_complete", ...)` if `world_step` reaches {self.max_num_steps}.
- Each `perform_action_in_environment` call submits your turn and automatically advances the world by one step once all active agents have submitted.
- Submit `DialogueChoice` when `is_in_dialog` is true, `PassStep` to advance one step without acting, or `WorldAction` otherwise (valid action names, supplied UUIDs, `null` for unused arguments).
- Call `FinishEpisode(reason="solved", ...)` only after `get_observation` confirms `taskProgress` is completed.

## Environment Guidelines
- Teleporting moves only you, not objects; pick up movable objects before transporting them.
- Rotate to face nearby objects before interacting; for `USE`, both `arg1` and `arg2` must be accessible simultaneously (`inventoryObjects` or `accessibleEnvironmentObjects`).
- If an action fails, use its message and `get_observation` to resolve the missing prerequisite rather than repeating the same action.

## Team Coordination
- Check `list_online_agents` at the start. Messages to `@{self.agent_nickname}` or `@all` arrive automatically between tool calls.
- Keep blackboard messages concise (subtask splits, measurements, findings — never routine action logs).
- When waiting on a teammate to finish a multi-step subtask before you can act again, call `wait_for_message` instead of taking dummy actions.
"""
