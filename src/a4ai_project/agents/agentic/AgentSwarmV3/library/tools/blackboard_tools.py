from typing import Any

from langchain.tools import ToolRuntime, tool

from a4ai_project.agents.agentic.AgentSwarmV3.library.blackboard import (
    Blackboard,
    WaitOutcome,
)
from a4ai_project.agents.agentic.AgentSwarmV3.library.swarm_middleware import (
    format_incoming_messages,
)


def _format_wait_outcome(outcome: WaitOutcome) -> str:
    if outcome.refused:
        return outcome.refusal_reason
    if outcome.messages:
        return format_incoming_messages(outcome.messages)
    if outcome.stopped:
        return "Episode finished by a teammate."
    return "Resumed from wait."


@tool
def post_message_in_blackboard(message: str, runtime: ToolRuntime[Any]) -> str:
    """Publish a message on the shared blackboard for teammates (`@nickname` or `@all`)."""
    ctx = runtime.context
    blackboard: Blackboard | None = getattr(ctx, "blackboard", None)
    if not blackboard:
        return "Blackboard not attached"

    posted_message = blackboard.post_message(ctx.agent_nickname, message)
    return f"Posted message into blackboard -> {posted_message.get_formatted_message()}"


@tool
def list_online_agents(runtime: ToolRuntime[Any]) -> str:
    """List agents connected to the blackboard and their status (`active` or `waiting`)."""
    ctx = runtime.context
    blackboard: Blackboard | None = getattr(ctx, "blackboard", None)
    if not blackboard:
        return "Blackboard not attached"

    clients = blackboard.list_clients()
    if not clients:
        return "No agents are online."

    lines = []
    for client in clients:
        you = " (you)" if client["nickname"] == ctx.agent_nickname else ""
        status = client.get("status", "active")
        lines.append(
            f"@{client['nickname']}{you} index={client['agent_idx']} "
            f"uuid={client['uuid']} status={status}"
        )
    return "\n".join(lines)


@tool
def read_recent_messages_from_blackboard(
    runtime: ToolRuntime[Any], limit: int = 10
) -> str:
    """Read the most recent blackboard messages in chronological order (oldest first)."""
    ctx = runtime.context
    blackboard: Blackboard | None = getattr(ctx, "blackboard", None)
    if not blackboard:
        return "Blackboard not attached"

    recent_newest_first = blackboard.read_messages(limit=limit)
    if not recent_newest_first:
        return "No messages available: []"

    chronological = list(reversed(recent_newest_first))
    lines = [
        f"#{m.id} [{m.created_at}] {m.author}: {m.body}" for m in chronological
    ]
    return "\n".join(lines)


@tool
def wait_for_message(runtime: ToolRuntime[Any]) -> str:
    """Pause until a teammate posts a blackboard message to you (or the episode ends).

    While waiting, active teammates continue advancing world steps on their own
    without waiting on you, and you consume zero LLM turns. Refuses if no active
    teammate remains to wake you.
    """
    ctx = runtime.context
    blackboard: Blackboard | None = getattr(ctx, "blackboard", None)
    if not blackboard:
        return "Blackboard not attached"

    outcome = blackboard.wait_for_message(ctx.agent_nickname)
    return _format_wait_outcome(outcome)
