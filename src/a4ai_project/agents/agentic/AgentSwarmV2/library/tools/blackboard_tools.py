from typing import Any, Literal

from langchain.tools import ToolRuntime, tool

from a4ai_project.agents.agentic.AgentSwarmV2.library.blackboard import (
    Blackboard,
    WaitOutcome,
)
from a4ai_project.agents.agentic.AgentSwarmV2.library.swarm_middleware import (
    format_incoming_messages,
)

BLACKBOARD_WAIT_TIMEOUT_SECONDS = 60.0


def _format_wait_outcome(outcome: WaitOutcome) -> str:
    if outcome.stopped:
        return "Episode finished by a peer."

    parts: list[str] = []
    if outcome.messages:
        parts.append(format_incoming_messages(outcome.messages))
    if outcome.signals:
        latest_by_kind: dict[str, dict[str, Any]] = {}
        for sig in outcome.signals:
            latest_by_kind[sig.kind] = {"sender": sig.sender, **sig.payload}
        parts.append(f"Signals received: {latest_by_kind}")
    if parts:
        return "\n".join(parts)

    if outcome.timed_out:
        return (
            f"No blackboard message arrived within {BLACKBOARD_WAIT_TIMEOUT_SECONDS:g}s. "
            "Check progress and decide what to do next."
        )
    return "Resumed from wait."


@tool
def post_message_in_blackboard(message: str, runtime: ToolRuntime[Any]) -> str:
    """Publish a message on the shared blackboard for teammates."""
    ctx = runtime.context
    blackboard: Blackboard | None = getattr(ctx, "blackboard", None)
    if not blackboard:
        return "Blackboard not attached"

    posted_message = blackboard.post_message(ctx.agent_nickname, message)
    return f"Posted message into blackboard -> {posted_message.get_formatted_message()}"


@tool
def list_online_agents(runtime: ToolRuntime[Any]) -> str:
    """List agents connected to the blackboard and their current status (active or standby).

    Call this before delegating to or waiting on a peer. If you are the only agent
    online, no peer message will arrive.
    """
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
    """Read the most recent public blackboard messages in chronological order (oldest first)."""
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
def wait_for_blackboard(
    runtime: ToolRuntime[Any],
    mode: Literal["message_only", "any_event"] = "message_only",
) -> str:
    """Block until blackboard activity arrives, consuming zero LLM turns while waiting.

    Args:
        mode:
            - 'message_only': Enter 'standby' status and sleep until a teammate sends
              a blackboard message (ignoring background step signals). Use this when
              a peer is handling a solo multi-step subtask and you are waiting on them.
            - 'any_event': Wake on either a blackboard message or an environment signal.
    """
    ctx = runtime.context
    blackboard: Blackboard | None = getattr(ctx, "blackboard", None)
    if not blackboard:
        return "Blackboard not attached"

    if blackboard.is_stopped():
        return "Episode finished by a peer."

    nickname = ctx.agent_nickname
    if mode == "message_only":
        if blackboard.has_pending_mail(nickname):
            outcome = blackboard.wait_for_events(
                nickname, messages_only=True, timeout=0.0
            )
            return _format_wait_outcome(outcome)

        ok, reason = blackboard.set_agent_status(nickname, "standby")
        if not ok:
            return reason
        try:
            outcome = blackboard.wait_for_events(
                nickname,
                messages_only=True,
                timeout=BLACKBOARD_WAIT_TIMEOUT_SECONDS,
            )
        finally:
            blackboard.set_agent_status(nickname, "active")
        return _format_wait_outcome(outcome)

    outcome = blackboard.wait_for_events(
        nickname,
        messages_only=False,
        timeout=BLACKBOARD_WAIT_TIMEOUT_SECONDS,
    )
    return _format_wait_outcome(outcome)
