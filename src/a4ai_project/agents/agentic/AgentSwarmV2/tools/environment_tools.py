import json
from pathlib import Path
from typing import Any

from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command

from a4ai_project.agents.agentic.AgentSwarmV2.agent_swarm_context import (
    AgentSwarmContext,
)
from a4ai_project.agents.agentic.AgentSwarmV2.library.swarm_middleware import (
    format_incoming_messages,
)
from a4ai_project.agents.shared_model import DialogueChoice, WorldAction
from a4ai_project.ui.board_data_manager import BoardDataManager

STEP_WAIT_TIMEOUT_SECONDS = 60.0


def _build_step_status(ctx: AgentSwarmContext) -> dict[str, Any]:
    """Shared stigmergic snapshot of who has acted or entered standby this step."""
    world_step = ctx.environment.step_counter()
    acted_indices = ctx.environment.acted_agent_indices()
    you_acted = ctx.agent_idx in acted_indices

    if ctx.blackboard is not None:
        clients = ctx.blackboard.list_clients()
        acted_this_step = [
            c["nickname"] for c in clients if c["agent_idx"] in acted_indices
        ]
        standby_agents = [
            c["nickname"] for c in clients if c.get("status") == "standby"
        ]
        pending_active_agents = [
            c["nickname"]
            for c in clients
            if c.get("status", "active") == "active"
            and c["agent_idx"] not in acted_indices
        ]
    else:
        acted_this_step = [ctx.agent_nickname] if you_acted else []
        standby_agents = []
        pending_active_agents = [] if you_acted else [ctx.agent_nickname]

    return {
        "world_step": world_step,
        "you_acted_this_step": you_acted,
        "acted_this_step": acted_this_step,
        "pending_active_agents": pending_active_agents,
        "standby_agents": standby_agents,
    }


@tool
def list_available_actions(runtime: ToolRuntime[AgentSwarmContext]):
    """List all valid actions an agent can perform in this environment."""
    return runtime.context.environment.list_known_actions()


@tool
def list_teleport_locations_available(runtime: ToolRuntime[AgentSwarmContext]):
    """List all named teleport destinations available in this environment."""
    return runtime.context.environment.list_teleport_locations()


@tool
def get_observation(runtime: ToolRuntime[AgentSwarmContext]):
    """Observe your surroundings, inventory, dialog state, task progress, and step_status.

    Pay attention to `is_in_dialog`: when in dialog, you must pass a `DialogueChoice`
    to `perform_action_in_environment`.
    """
    ctx = runtime.context
    obs = ctx.environment.get_observation(ctx.agent_idx)
    obs.pop("vision", None)
    obs["step_status"] = _build_step_status(ctx)
    return obs


@tool
def perform_action_in_environment(
    action: WorldAction | DialogueChoice, runtime: ToolRuntime[AgentSwarmContext]
):
    """Attempt one environment action in the current world step.

    Each agent may attempt at most one action per world step. Check the returned
    `step_status` afterward:
    - If `pending_active_agents` is empty, call `tick_environment_world(from_step=...)`.
    - If `pending_active_agents` is non-empty, call `wait_for_next_step(current_step=...)`.
    """
    ctx = runtime.context
    action_dict = action.model_dump(mode="json")

    result = ctx.environment.perform_action(ctx.agent_idx, action_dict)
    succeeded = result.get("success") is True
    result["success"] = succeeded
    result["step_status"] = _build_step_status(ctx)

    print(f"ACTION ({ctx.agent_nickname}): {action}")
    print(f"ACTION RESULT ({ctx.agent_nickname}): {result}")

    count_key = "actions_succeeded" if succeeded else "actions_failed"
    return Command(
        update={
            count_key: 1,
            "messages": [
                ToolMessage(
                    content=json.dumps(result), tool_call_id=runtime.tool_call_id
                )
            ],
        }
    )


@tool
def tick_environment_world(from_step: int, runtime: ToolRuntime[AgentSwarmContext]):
    """Advance the shared world simulation from `from_step` to `from_step + 1`.

    Args:
        from_step: The `world_step` you intend to advance from. If a peer already
            advanced that step, this safely becomes a no-op instead of double-ticking.
    """
    ctx = runtime.context
    environment = ctx.environment
    response = environment.tick(from_step=from_step)
    step = response.get("world_step", environment.step_counter())

    if response.get("success") and not response.get("already_advanced"):
        print(f"-----------> STEP: {step} (by {ctx.agent_nickname})")
        environment.save_shared_frame()
        BoardDataManager(frame_dir=Path(environment.frame_dir())).save_current_step(
            step
        )
        if ctx.blackboard is not None:
            ctx.blackboard.publish_signal(
                "step_advanced",
                {"world_step": step},
                sender=ctx.agent_nickname,
                exclude=ctx.agent_nickname,
            )

    return {
        **response,
        "world_step": step,
        "step_status": _build_step_status(ctx),
    }


@tool
def wait_for_next_step(current_step: int, runtime: ToolRuntime[AgentSwarmContext]):
    """Block until the world advances past `current_step` or a blackboard message arrives.

    Use this after you have acted in `current_step` while `pending_active_agents`
    still need to finish their step.
    """
    ctx = runtime.context
    env = ctx.environment

    if env.step_counter() > current_step:
        return {
            "resumed": "step_advanced",
            "step_status": _build_step_status(ctx),
        }

    if ctx.blackboard is None:
        return {
            "resumed": "no_blackboard",
            "step_status": _build_step_status(ctx),
        }

    outcome = ctx.blackboard.wait_for_events(
        ctx.agent_nickname,
        messages_only=False,
        stop_if=lambda: env.step_counter() > current_step,
        timeout=STEP_WAIT_TIMEOUT_SECONDS,
    )

    payload: dict[str, Any] = {
        "stopped": outcome.stopped,
        "timed_out": outcome.timed_out,
        "step_status": _build_step_status(ctx),
    }
    if outcome.messages:
        payload["incoming_messages"] = format_incoming_messages(outcome.messages)
    return payload
