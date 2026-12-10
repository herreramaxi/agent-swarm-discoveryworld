from dataclasses import dataclass, field
import operator
from pathlib import Path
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
from a4ai_project.agents.agentic.common.middleware.compaction_middleware import (
    build_compaction_middleware,
)
from a4ai_project.agents.agentic.common.middleware.episodic_middleware import (
    EpisodicMiddleware,
)
from a4ai_project.agents.agentic.common.middleware.skill_middleware import SkillMiddleware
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
    use_memory: bool = False
    memory_dir: str | Path | None = None
    enable_compaction: bool = False
    compaction_trigger_tokens: int = 28_000
    compaction_keep_messages: int = 10
    agent: Any | None = None
    message_history: list[Any] = field(default_factory=list)
    uuid: int = 0
    actions_succeeded: int = 0
    actions_failed: int = 0

    def __post_init__(self) -> None:
        self.uuid = self.environment.agent_uuid(self.agent_idx)
        middleware = build_swarm_middleware()
        if self.enable_compaction:
            middleware.append(
                build_compaction_middleware(
                    model=self.model,
                    trigger_tokens=self.compaction_trigger_tokens,
                    keep_messages=self.compaction_keep_messages,
                )
            )
        if self.use_memory:
            base = Path(self.memory_dir) if self.memory_dir is not None else None
            middleware.append(
                SkillMiddleware(skills_location=base / "skills" if base else None)
            )
            middleware.append(
                EpisodicMiddleware(
                    episodic_location=base / "episodic" if base else None
                )
            )
        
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
            middleware=middleware,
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

    def summarize_episode(self):
        prompt= HumanMessage(
            f"Episode finished. In 4-5 concise bullets, summarize as @{self.agent_nickname}: "
            "(1) subtasks attempted, (2) action errors hit and what fixed them, "
            "(3) reusable environment/coordination lessons. Do NOT include UUIDs or coordinates."
        )
        
        response = self.model.invoke([*self.message_history, prompt])
        return f"### @{self.agent_nickname}, episode summary:\n{response.text}"
            

    def _get_system_prompt(self) -> str:
        return f"""You are DiscoveryWorld agent @{self.agent_nickname} (agent_idx={self.agent_idx}, uuid={self.uuid}).
Accomplish the task accurately and efficiently, collaborating with any teammates online.
Prefer fewer world steps, but never end the episode early.
Introduce yourself in the blackboard so other agents are aware of you.

## Execution Rules
- Each `perform_action_in_environment` call submits your turn and automatically advances the world by one step once all active agents have submitted.
- Submit `DialogueChoice` when `is_in_dialog` is true, `PassStep` to advance one step without acting, or `WorldAction` otherwise (valid action names, supplied UUIDs, `null` for unused arguments).
- Call `FinishEpisode(reason="solved", ...)` only after `get_observation` shows `taskProgress` is completed (`completed: true`).
- Call `FinishEpisode(reason="cannot_complete", ...)` only when `world_step` has reached {self.max_num_steps}.
- If the task is not completed and `world_step` is still below the limit, keep working — do not call `FinishEpisode`.

## Environment Guidelines
- Teleporting moves only you, not objects; pick up movable objects before transporting them.
- Rotate to face nearby objects before interacting; for `USE`, both `arg1` and `arg2` must be accessible simultaneously (`inventoryObjects` or `accessibleEnvironmentObjects`).
- If an action fails, use its message and `get_observation` to resolve the missing prerequisite rather than repeating the same action.

## Team Coordination
- Check `list_online_agents` at the start. Address only nicknames from that list. Messages to `@{self.agent_nickname}` or `@all` arrive automatically between tool calls.
- When posting, always address peers with `@nickname` (or `@all` for shared findings). Use `@nickname` for handoffs, subtask claims, help requests, and directed questions — never bare names like "agent-1" or vague "you".
- Keep blackboard messages concise (subtask splits, measurements, findings — never routine action logs).
- When waiting on a teammate to finish a multi-step subtask before you can act again, call `wait_for_message` instead of taking dummy actions.
"""
