"""Live view of a run: agent frames beside the blackboard.

The message list stays HTML. Several authors share one compact column, and a
chat bubble per row was too tall for that. Everything else is Streamlit layout.
"""

from __future__ import annotations

import html
from pathlib import Path

from PIL import Image
import streamlit as st

from a4ai_project.agents.agentic.AgentSwarm.communication.blackboard import BoardMessage
from a4ai_project.ui.board_data_manager import BoardDataManager
from a4ai_project.ui.board_view import BOARD_CSS, DARK_VARS, PANEL_HEIGHT, agent_fields, messages_html, scorecard_html, stats_html

# The header rule keeps the first row under Streamlit's toolbar. The message
# classes belong to the HTML list. Frames stay pixelated so the viewports
# are not resampled by the browser.
PAGE_CSS = f"""
<style>
[data-testid="stHeader"], [data-testid="stToolbar"] {{ height: 2rem !important; min-height: 2rem !important; }}
[data-testid="stToolbar"] button {{ padding-top: 0; padding-bottom: 0; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 2.1rem; padding-bottom: 0.6rem; }}
[data-testid="stMainBlockContainer"] h2 {{ padding-top: 0; }}
{BOARD_CSS}
[data-testid="stImage"] img {{ image-rendering: pixelated; }}
:is([data-testid="stLayoutWrapper"]:has(> .st-key-agents), [data-testid="stLayoutWrapper"]:has(> .st-key-board)) {{
    flex: 0 0 max(320px, calc(100vh - var(--bb-panels-top, 400px) - 16px)) !important;
    height: max(320px, calc(100vh - var(--bb-panels-top, 400px) - 16px)) !important;
}}
.st-key-agents, .st-key-board {{ height: 100% !important; }}
[data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > script) {{ display: none; }}
.st-key-board [data-testid="stMarkdownContainer"] {{ font-size: inherit; }}
</style>
"""

# The header height depends on the window width, so the panels' top edge is
# measured and published as --bb-panels-top for the height rule above.
FIT_PANELS_JS = """
<script>
if (!window.bbFitPanels) {
  window.bbFitPanels = setInterval(() => {
    const panel = document.querySelector('.st-key-board');
    if (!panel) return;
    const scroller = document.querySelector('[data-testid="stMain"]');
    const top = panel.parentElement.getBoundingClientRect().top + (scroller ? scroller.scrollTop : 0);
    document.documentElement.style.setProperty('--bb-panels-top', Math.round(top) + 'px');
  }, 500);
}
</script>
"""

st.set_page_config(page_title="Swarm Monitor", layout="wide")
st.markdown(PAGE_CSS, unsafe_allow_html=True)
st.html(FIT_PANELS_JS, unsafe_allow_javascript=True)
if st.context.theme.type == "dark":
    st.markdown(f"<style>:root {{ {DARK_VARS} }}</style>", unsafe_allow_html=True)


# Header ---------------------------------------------------------------------


def show_header(info: dict, agent_count: int, messages: list[BoardMessage], scorecard: dict | None) -> None:
    scenario = info.get("scenario") or "—"
    difficulty = info.get("difficulty") or "—"
    count = info.get("agents") or agent_count
    task = BoardDataManager.task_text(info, messages) or "No task description yet."
    stats = {"scenario": scenario, "difficulty": difficulty, "agents": count, "messages": len(messages)}
    st.header("Swarm Monitor", anchor=False)
    st.markdown(
        stats_html(stats)
        + f"<div class='bb-task'>{html.escape(task)}</div>"
        + (scorecard_html(scorecard) if scorecard else ""),
        unsafe_allow_html=True,
    )


# Agents ---------------------------------------------------------------------


def square_image(path: Path) -> Image.Image:
    """Letterbox the frame into a square without resampling its pixels."""
    frame = Image.open(path).convert("RGB")
    side = max(frame.width, frame.height)
    if frame.width == side and frame.height == side:
        return frame
    canvas = Image.new("RGB", (side, side), (17, 24, 39))
    canvas.paste(frame, ((side - frame.width) // 2, (side - frame.height) // 2))
    return canvas


def show_agent_card(agent_idx: int, identity: dict, frame: tuple[int, Path] | None) -> None:
    nickname, name, uuid_text = agent_fields(agent_idx, identity)
    with st.container(border=True):
        st.markdown(f"**{nickname}**")
        if name:
            st.caption(f"name {name}")
        with st.container(horizontal=True, gap="small"):
            st.badge(f"idx {agent_idx}", color="gray")
            st.badge(f"uuid {uuid_text}", color="gray")
        if frame is None:
            st.caption("No frame yet.")
        else:
            step, path = frame
            st.image(square_image(path), width="stretch", output_format="PNG")
            st.badge(f"step {step}", color="gray")
        st.caption("Traces")


def show_agents(identities: dict[int, dict], frames: dict[int, tuple[int, Path]]) -> None:
    agent_idxs = sorted(set(frames) | set(identities))
    with st.container(gap="small"):
        st.caption("Agents")
        with st.container(height=PANEL_HEIGHT, border=True, key="agents"):
            if not agent_idxs:
                st.caption("No agents yet.")
                return
            for start in range(0, len(agent_idxs), 2):
                row = st.columns(2, gap="small")
                for column, agent_idx in zip(row, agent_idxs[start : start + 2]):
                    with column:
                        show_agent_card(
                            agent_idx,
                            identities.get(agent_idx, {}),
                            frames.get(agent_idx),
                        )


# Messages -------------------------------------------------------------------


def show_messages(messages: list[BoardMessage]) -> None:
    with st.container(gap="small"):
        st.caption("Blackboard")
        with st.container(height=PANEL_HEIGHT, border=True, key="board", autoscroll=True):
            if not messages:
                st.caption("No messages.")
                return
            st.markdown(messages_html(messages), unsafe_allow_html=True)


# Page -----------------------------------------------------------------------


@st.fragment(run_every="1s")
def render_main_page2() -> None:
    board = BoardDataManager.latest()
    frames = board.latest_agent_frames() if board else {}
    identities = board.agent_identities() if board else {}
    info = board.run_info() if board else {}
    scorecard = board.scorecard() if board else None
    messages = board.load_messages() if board else []
    show_header(info, len(frames) or len(identities), messages, scorecard)
    agents_column, board_column = st.columns([1, 1.2], gap="medium")
    with agents_column:
        show_agents(identities, frames)
    with board_column:
        show_messages(messages)


render_main_page2()
