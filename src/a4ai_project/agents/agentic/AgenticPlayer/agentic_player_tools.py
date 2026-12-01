from a4ai_project.agents.agentic.AgentSwarm.agent_swarm_context import AgentSwarmContext, AgentSwarmContext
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
    return runtime.context.environment.listKnownActions(limited=False)

@tool
def list_teleport_locations_available(runtime: ToolRuntime[AgenticPlayerContext]):
    """List all the available teleport locations an agent can use to teleport within a given enviroment. 
    These teleport locations would not change once the environment is created.
    """
    return runtime.context.environment.listTeleportLocationsDict()

@tool
def get_observation(runtime: ToolRuntime[AgenticPlayerContext]):
    """Observe your surroundings and public task progress.
    Pay attention to flag is_in_dialog. If the agent is in dialog means a dialogue action must be performed.
    """
    
    agent_idx = runtime.context.agent_idx
    env = runtime.context.environment
    
    obs = env.getAgentObservation(agentIdx=agent_idx)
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

    result = env.performAgentAction(agentIdx=agent_idx, actionJSON=action_dict)
    if result.get("success") is False:
        result = {**result, "message": env.ui[agent_idx].lastActionMessage}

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
def tick_environment_world(runtime: ToolRuntime[AgenticPlayerContext]):
    """Advances the world simulation by 1 step
    
    Important:
    - This tool requires coordination between agents, use blackboard for that.
    - Only call this once all active agents have submitted their action for the current step.
    - Once this tools is executed, notify other agents in the environment via blackboard."""
    
    ctx =  runtime.context
    environment = ctx.environment
    response = environment.tick()
    if response["success"]:
        step = environment.world.getStepCounter()
        print(f"-----------> STEP: {environment.world.getStepCounter()}")
        # ctx.blackboard.broadcast_message(author= ctx.agent_nickname, 
        #                                  message = f"I have advanced the world to step {step}.",   
        #                                  sender_idx= ctx.agent_idx
        #                                  )
    return { **response, "world_step": step }

@tool
def tick_environment_world_old(runtime: ToolRuntime[AgenticPlayerContext]):
    """Advance the DiscoveryWorld simulation by one step.

    Call this tool only once per step, after every agent has performed exactly
    one action in that step.
    """
    environment = runtime.context.environment
    response = environment.tick()
    if response["success"]:
        print(f"-----------> STEP: {environment.world.getStepCounter()}")
    else:
        print("-----------> tick_environment_world FAILED")
    return response
        
