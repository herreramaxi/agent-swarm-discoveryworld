from langchain.tools import ToolRuntime, tool

from a4ai_project.agents.agentic.AgentSwarm.agent_swarm_context import AgentSwarmContext

@tool
def post_message_in_blackboard(message: str,runtime: ToolRuntime[AgentSwarmContext],):
    """Publish a message on the shared blackboard."""
    ctx = runtime.context
    
    if not ctx.blackboard :
        return "Blackboard not attached"
    
    posted_message = ctx.blackboard.post_message(ctx.agent_nickname, message)
    
    return f"Posted message into blackboard -> {posted_message.get_formatted_messsage()}"

@tool
def list_online_agents(runtime: ToolRuntime[AgentSwarmContext]):
    """List agents connected to the blackboard.

    Call this before waiting for a peer or addressing one by nickname.
    If the list contains only you, no peer message will arrive.
    """
    ctx = runtime.context

    if not ctx.blackboard:
        return "Blackboard not attached"

    clients = ctx.blackboard.list_clients()
    if not clients:
        return "No agents are online."

    lines = []
    for client in clients:
        you = " (you)" if client["nickname"] == ctx.agent_nickname else ""
        lines.append(
            f"@{client['nickname']}{you} index={client['agent_idx']} uuid={client['uuid']}"
        )
    return "\n".join(lines)

@tool    
def read_recent_messages_from_blackboard(runtime: ToolRuntime[AgentSwarmContext], limit:int =10):
    """Read blackboard messages after your last read message ID."""
    ctx = runtime.context
    
    if not ctx.blackboard :
        return "Blackboard not attached"
    
    messages = ctx.blackboard.read_messages(limit=limit)
    
    if not messages:        
        return "No messages available: []"
                
    return messages
    
# @tool
# async def wait_for_blackboard_message(
#     runtime: ToolRuntime[AgentContext],
#     timeout_seconds: int = 20,
# ) -> str:
#     """Wait for a blackboard notification or until the timeout expires."""
#     ctx = runtime.context
        
#     notified = await ctx.blackboard.wait(ctx.agent_idx, timeout_seconds)
#     return "Notification received." if notified else "Wait timed out."    
