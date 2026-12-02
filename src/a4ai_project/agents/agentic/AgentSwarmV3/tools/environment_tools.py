from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command

from a4ai_project.agents.agentic.AgentSwarm.environment.environment_manager import (
    SharedEnvironment,
)
from a4ai_project.agents.agentic.AgentSwarmV3.agent_swarm_context import (
    AgentSwarmContext,
)
from a4ai_project.agents.shared_model import DialogueChoice, PassStep, WorldAction
from a4ai_project.ui.board_data_manager import BoardDataManager


def make_world_step_advancer(
    environment: SharedEnvironment,
    board_data_manager: BoardDataManager | None = None,
) -> Callable[[int], dict[str, Any]]:
    """Create the deterministic `on_advance` callback invoked once per completed step barrier."""
    board = board_data_manager or BoardDataManager(
        frame_dir=Path(environment.frame_dir())
    )

    def _advance(_phase: int) -> dict[str, Any]:
        response = environment.tick()
        step = environment.step_counter()
        if response.get("success"):
            print(f"-----------> STEP: {step} (auto-tick)")
            environment.save_shared_frame()
            board.save_current_step(step)
        else:
            print(f"-----------> auto-tick FAILED: {response}")
        return {
            "tick_success": bool(response.get("success")),
            "world_step": step,
        }

    return _advance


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
    """Observe your surroundings, inventory, dialog state, and task progress.

    When `is_in_dialog` is true, submit a `DialogueChoice` to `perform_action_in_environment`.
    """
    ctx = runtime.context
    obs = ctx.environment.get_observation(ctx.agent_idx)
    obs.pop("vision", None)
    return obs


@tool
def perform_action_in_environment(
    action: WorldAction | DialogueChoice | PassStep,
    runtime: ToolRuntime[AgentSwarmContext],
):
    """Submit your turn for the current world step and auto-advance the simulation.

    Once every active agent has submitted an action (or `PassStep`), the world
    automatically advances by one step and returns the updated `world_step`.
    """
    ctx = runtime.context

    if ctx.blackboard is not None and ctx.blackboard.is_stopped():
        return "Episode already finished by a teammate."

    current_step = ctx.environment.step_counter()
    if current_step >= ctx.max_num_steps:
        limit_payload = {
            "errors": [f"Maximum world steps ({ctx.max_num_steps}) reached."],
            "success": False,
            "world_step": current_step,
            "step_limit_reached": True,
            "message": (
                f"Step limit ({ctx.max_num_steps}) reached. "
                "Call FinishEpisode now."
            ),
        }
        return json.dumps(limit_payload)

    state_update: dict[str, Any] = {}
    if isinstance(action, PassStep):
        result: dict[str, Any] = {
            "errors": [],
            "success": True,
            "passed": True,
            "message": "Passed step without acting.",
        }
        print(f"ACTION ({ctx.agent_nickname}): PassStep")
    else:
        action_dict = action.model_dump(mode="json")
        result = ctx.environment.perform_action(ctx.agent_idx, action_dict)
        succeeded = result.get("success") is True
        result["success"] = succeeded
        count_key = "actions_succeeded" if succeeded else "actions_failed"
        state_update[count_key] = 1
        print(f"ACTION ({ctx.agent_nickname}): {action}")
        print(f"ACTION RESULT ({ctx.agent_nickname}): {result}")

    _, tick_info, stopped = ctx.step_barrier.arrive_and_await(ctx.agent_nickname)
    if isinstance(tick_info, dict):
        new_step = tick_info["world_step"]
        result["world_step"] = new_step
        if new_step >= ctx.max_num_steps:
            result["step_limit_reached"] = True
    else:
        result["world_step"] = ctx.environment.step_counter()
        if stopped:
            result["episode_stopped"] = True

    return Command(
        update={
            **state_update,
            "messages": [
                ToolMessage(
                    content=json.dumps(result), tool_call_id=runtime.tool_call_id
                )
            ],
        }
    )
