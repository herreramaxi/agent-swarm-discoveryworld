from langchain.agents.middleware import SummarizationMiddleware
from langchain.agents.middleware.summarization import DEFAULT_SUMMARY_PROMPT
from langchain_core.language_models.chat_models import BaseChatModel

_DISCOVERY_PRESERVATION_RULES = """<discoveryworld_preservation_rules>
- Preserve ALL exact numerical measurements, sensor channels, frequencies, temperatures, densities, gaps, radiation values, protein profiles, and candidate formulas verbatim (never round or omit numbers).
- Preserve which crystals, reactors, instruments, species, statues, or locations have already been inspected, staged, or ruled out (keep relevant object UUIDs still needed for upcoming actions).
- Preserve any loaded skill procedure steps and @teammate role splits, claims, or pending blackboard handoffs.
</discoveryworld_preservation_rules>

<messages>"""

if "<messages>" not in DEFAULT_SUMMARY_PROMPT:
    raise RuntimeError(
        "Unexpected DEFAULT_SUMMARY_PROMPT format in langchain.agents.middleware.summarization"
    )

DISCOVERY_SUMMARY_PROMPT: str = DEFAULT_SUMMARY_PROMPT.replace(
    "<messages>", _DISCOVERY_PRESERVATION_RULES, 1
)


def build_compaction_middleware(
    model: str | BaseChatModel,
    *,
    trigger_tokens: int = 28_000,
    keep_messages: int = 10,
) -> SummarizationMiddleware:
    """Build LangChain's out-of-the-box SummarizationMiddleware tuned for DiscoveryWorld trajectories."""
    return SummarizationMiddleware(
        model=model,
        trigger=("tokens", trigger_tokens),
        keep=("messages", keep_messages),
        trim_tokens_to_summarize=None,
        summary_prompt=DISCOVERY_SUMMARY_PROMPT,
    )
