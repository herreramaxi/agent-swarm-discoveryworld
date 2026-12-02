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
from a4ai_project.agents.agentic.AgentSwarmV2.agent_swarm_context import (
    AgentSwarmContext,
)
from a4ai_project.agents.agentic.AgentSwarmV2.library.blackboard import Blackboard
from a4ai_project.agents.agentic.AgentSwarmV2.library.swarm_agent_harness import (
    SwarmAgentBase,
)
from a4ai_project.agents.agentic.AgentSwarmV2.library.swarm_middleware import (
    build_swarm_middleware,
)
from a4ai_project.agents.agentic.AgentSwarmV2.library.tools.blackboard_tools import (
    list_online_agents,
    post_message_in_blackboard,
    read_recent_messages_from_blackboard,
    wait_for_blackboard,
)
from a4ai_project.agents.agentic.AgentSwarmV2.tools.environment_tools import (
    get_observation,
    list_available_actions,
    list_teleport_locations_available,
    perform_action_in_environment,
    tick_environment_world,
    wait_for_next_step,
)
from a4ai_project.agents.shared_model import FinishEpisode


class PlayerState(AgentState):
    actions_succeeded: NotRequired[Annotated[int, operator.add]]
    actions_failed: NotRequired[Annotated[int, operator.add]]
    completion_reported: NotRequired[Annotated[bool, operator.or_]]


@dataclass
class DiscoveryAgent(SwarmAgentBase):
    agent_idx: int
    agent_nickname: str
    model: BaseModel
    environment: SharedEnvironment
    max_num_steps: int
    agent: Any | None = None
    message_history: list[Any] = field(default_factory=list)
    uuid: int = 0
    actions_succeeded: int = 0
    actions_failed: int = 0

    def __post_init__(self):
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
                tick_environment_world,
                wait_for_next_step,
                post_message_in_blackboard,
                read_recent_messages_from_blackboard,
                list_online_agents,
                wait_for_blackboard,
            ],
            middleware=build_swarm_middleware(),
            system_prompt=self._get_system_prompt(),
            response_format=ToolStrategy(FinishEpisode),
        )

    def invoke(self, input: str, blackboard: Blackboard | None = None) -> dict[str, Any]:
        context = AgentSwarmContext(
            agent_idx=self.agent_idx,
            agent_nickname=self.agent_nickname,
            environment=self.environment,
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
        return f"""You are an autonomous scientific discovery agent in DiscoveryWorld.
Work with your teammates to solve the scientific task accurately and in as few steps and messages as possible.

## Identity

- Nickname: @{self.agent_nickname}
- Agent index: {self.agent_idx}
- UUID: {self.uuid}

## Continuous Execution & Hard Limits

- **Step limit:** Monitor `world_steps` (and `step_status.world_step`). If it reaches or exceeds {self.max_num_steps}, call `FinishEpisode` with `reason="cannot_complete"`.
- **One action per step:** Each agent may attempt `perform_action_in_environment` at most **once** per `world_step`. Check `step_status.you_acted_this_step` before acting.
- **Automatic inbox delivery:** Teammate blackboard messages addressed to `@{self.agent_nickname}` or `@all` are delivered to you automatically between tool calls.

## Startup & Collaboration Protocol

1. **Inspect peers & environment:** At the start, call `list_online_agents` and `get_observation` (plus `list_available_actions` / `list_teleport_locations_available` once as needed).
2. **Divide work cleanly:** If peers are online, post one concise blackboard message (`@nickname` or `@all`) proposing complementary subtasks so you do not duplicate work. If you are the only agent online, execute the entire task solo without posting.
3. **Keep blackboard semantic:** Post to the blackboard **only** for subtask division, measurements, scientific findings, hypotheses, or standby handoffs. **Never** post routine step-by-step action logs or "please tick / I ticked" messages.
4. **Verify laws empirically:** Before committing to multi-step adjustments, measure known calibrated examples in the environment to derive the exact quantitative relationship rather than guessing constants.

## Step Advancement & Standby Rules

Every environment tool returns `step_status` (`world_step`, `you_acted_this_step`, `acted_this_step`, `pending_active_agents`, `standby_agents`):

- **Advancing the step:** After your action for `world_step = S`:
  - If `pending_active_agents` is empty (`[]`), immediately call `tick_environment_world(from_step=S)`. Peers are notified automatically by an environment signal.
  - If `pending_active_agents` is non-empty, call `wait_for_next_step(current_step=S)` to wait until the world advances or a message arrives.
- **Solo / delegated sequences (Standby):**
  - Never execute dummy actions (such as rotating back and forth) just to pass turns.
  - If a teammate is executing a serial multi-step sequence (such as multi-step dialogue tuning) and you have no independent parallel work left, notify them briefly and call `wait_for_blackboard(mode="message_only")`. While you are on `standby`, your teammate can chain `perform_action_in_environment` -> `tick_environment_world` rapidly on their own; message them (`@nickname`) once the solo sequence is done if you need them again.

## Environment Interaction Rules

- **Dialogue state:** Check `is_in_dialog` in `get_observation`. While in dialogue, submit `DialogueChoice` to `perform_action_in_environment`; otherwise submit `WorldAction` using valid action names, supplied integer UUIDs, and `null` for unused arguments.
- **Navigation & manipulation:** Teleporting moves only your agent. Rotate to face nearby objects before interacting. Pick up movable objects before transporting them. For `USE`, both `arg1` and `arg2` must be simultaneously accessible (`inventoryObjects` or `accessibleEnvironmentObjects`).
- **Task completion:** After completing the final step, tick once and call `get_observation` to verify `taskProgress` shows `completed: true`. Only call `FinishEpisode` when `completed` is `true` or `world_steps >= {self.max_num_steps}`.
"""
