from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    Runtime,
    before_model,
    wrap_model_call,
)
from langchain.messages import HumanMessage

from a4ai_project.agents.agentic.AgentSwarmV3.library.blackboard import (
    Blackboard,
    BoardMessage,
)


def format_incoming_messages(messages: list[BoardMessage]) -> str:
    if len(messages) == 1:
        m = messages[0]
        return (
            f"Blackboard message received => author: {m.author}, "
            f"body: {m.body}, created_at: {m.created_at}"
        )
    lines = ["Blackboard messages received (oldest first):"]
    for m in messages:
        lines.append(f"- [{m.created_at}] {m.author}: {m.body}")
    return "\n".join(lines)

#Declares allowed jump targets: can_jump_to=["end"] tells LangChain this hook is permitted to jump straight to "end" 
#(skipping the model call and remaining downstream hooks). Without declaring the target, a jump is rejected at runtime.
@before_model(can_jump_to=["end"])
def swarm_mailbox_middleware(
    state: AgentState[Any], runtime: Runtime[Any]
) -> dict[str, Any] | None:
    """Stop cleanly when the swarm finishes and push unread peer mail before LLM calls."""
    ctx = runtime.context
    blackboard: Blackboard | None = getattr(ctx, "blackboard", None)
    if blackboard is None:
        return None

    if blackboard.is_stopped():
        #https://docs.langchain.com/oss/python/langchain/middleware/custom#agent-jumps
        return {"jump_to": "end"}

    nickname: str | None = getattr(ctx, "agent_nickname", None)
    if not nickname:
        return None

    unread = blackboard.drain_messages(nickname)
    if not unread:
        return None

    return {"messages": [HumanMessage(content=format_incoming_messages(unread))]}


@wrap_model_call
def sequential_tool_calls_middleware(
    request: ModelRequest[Any], handler: Any
) -> ModelResponse[Any]:
    """Execute tool calls one at a time so stateful actions never race within a turn."""
    settings = {**request.model_settings, "parallel_tool_calls": False}
    return handler(request.override(model_settings=settings))


def build_swarm_middleware() -> list[AgentMiddleware[Any, Any]]:
    """Standard middleware stack for any continuous ReAct agent in a Swarm."""
    return [swarm_mailbox_middleware, sequential_tool_calls_middleware]
