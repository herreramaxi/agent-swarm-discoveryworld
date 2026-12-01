from pathlib import Path

from a4ai_project.agents.agentic.AgentSwarm.agent_swarm_context import AgentSwarmContext, AgentSwarmContext
from a4ai_project.ui.board_data_manager import BoardDataManager
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command

from a4ai_project.agents.agentic.AgenticPlayer.agentic_player_context import AgenticPlayerContext
from a4ai_project.agents.shared_model import DialogueChoice, WorldAction

@tool
def list_available_actions(runtime: ToolRuntime[AgenticPlayerContext]):
    """List all the available actions an agent can perform in a given enviroment. 
    These actions would not change once the environment is created.
    """
    return runtime.context.environment.list_known_actions()

@tool
def list_teleport_locations_available(runtime: ToolRuntime[AgenticPlayerContext]):
    """List all the available teleport locations an agent can use to teleport within a given enviroment. 
    These teleport locations would not change once the environment is created.
    """
    return runtime.context.environment.list_teleport_locations()

@tool
def get_observation(runtime: ToolRuntime[AgenticPlayerContext]):
    """Observe your surroundings and public task progress.
    Pay attention to flag is_in_dialog. If the agent is in dialog means a dialogue action must be performed.
    """
    
    agent_idx = runtime.context.agent_idx
    env = runtime.context.environment

    obs = env.get_observation(agent_idx)
    obs.pop("vision", None)
    # print(obs)
    return obs
    
@tool
def perform_action_in_environment(action: WorldAction| DialogueChoice , runtime: ToolRuntime[AgenticPlayerContext]):
    """Attempt one action in the environment.

    On failure, diagnose the returned message and choose a corrected or
    prerequisite action before continuing.

    Notify other agents in the environment via blackboard.
    Args:
        action (ActionResponse | DialogResponse): The action to be performed in the environment.
            The action can be DialogResponse only if agent is within dialogue.
    """    
    context = runtime.context
    agent_idx = context.agent_idx
    env = context.environment
    action_dict = action.model_dump(mode="json")

    result = env.perform_action(agent_idx, action_dict)

    succeeded = result.get("success") is True
    result["success"] = succeeded
    print(f"ACTION: {action}")
    print(f"ACTION RESULT: {result}")

    count_key = "actions_succeeded" if succeeded else "actions_failed"
    return Command(update={
        count_key: 1,
        "messages": [
            ToolMessage(content=str(result), tool_call_id=runtime.tool_call_id)
        ],
    })

@tool
def tick_environment_world_old(runtime: ToolRuntime[AgenticPlayerContext]):
    """Advance the DiscoveryWorld simulation by one step.

    Call this tool only once per step, after every agent has performed exactly
    one action in that step.
    """
    environment = runtime.context.environment
    response = environment.tick()
    step = environment.step_counter()
    if response.get("success"):
        print(f"-----------> STEP: {step}")
        environment.save_shared_frame()
        BoardDataManager(frame_dir=Path(environment.frame_dir())).save_current_step(step)
    else:
        print("-----------> tick_environment_world FAILED")
    return response
        
