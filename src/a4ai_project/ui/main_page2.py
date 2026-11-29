"""Live view of a run: agent frames beside the blackboard.

The message list stays HTML. Several authors share one compact column, and a
chat bubble per row was too tall for that. Everything else is Streamlit layout.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
import streamlit as st

from a4ai_project.communication.blackboard import BoardMessage
from a4ai_project.ui.board_data import (
    agent_identities,
    latest_agent_frames,
    latest_run_dir,
    load_messages,
    run_info,
    task_text,
)
from a4ai_project.ui.board_view import BOARD_CSS, PANEL_HEIGHT, agent_fields, messages_html

# The header rule keeps the first row under Streamlit's toolbar. The message
# classes belong to the HTML list. Frames stay pixelated so the viewports
# are not resampled by the browser.
PAGE_CSS = f"""
<style>
[data-testid="stHeader"] {{ height: 2.25rem; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 2.6rem; padding-bottom: 0.6rem; }}
{BOARD_CSS}
[data-testid="stImage"] img {{ image-rendering: pixelated; }}
</style>
"""

st.set_page_config(page_title="Blackboard", layout="wide")
st.markdown(PAGE_CSS, unsafe_allow_html=True)


# Header ---------------------------------------------------------------------


def show_header(info: dict, agent_count: int, messages: list[BoardMessage]) -> None:
    scenario = info.get("scenario") or "—"
    difficulty = info.get("difficulty") or "—"
    count = info.get("agents") or agent_count
    task = task_text(info, messages) or "No task description yet."
    with st.container(horizontal=True, vertical_alignment="center"):
        st.header("Blackboard", anchor=False)
        with st.container(
            horizontal=True,
            horizontal_alignment="right",
            vertical_alignment="center",
            gap="small",
            width="content",
        ):
            st.badge(f"Scenario {scenario}", color="gray")
            st.badge(f"Difficulty {difficulty}", color="gray")
            st.badge(f"Agents {count}", color="gray")
    with st.container(height=90, border=False):
        st.caption(task)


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
        st.caption("Messages")
        with st.container(height=PANEL_HEIGHT, border=True, key="board"):
            if not messages:
                st.caption("No messages.")
                return
            st.markdown(messages_html(messages), unsafe_allow_html=True)


# Page -----------------------------------------------------------------------


@st.fragment(run_every="1s")
def render_main_page2() -> None:
    run_dir = latest_run_dir()
    frames = latest_agent_frames(run_dir) if run_dir is not None else {}
    identities = agent_identities(run_dir)
    info = run_info(run_dir)
    messages = load_messages()
    show_header(info, len(frames) or len(identities), messages)
    agents_column, board_column = st.columns([1.15, 1], gap="medium")
    with agents_column:
        show_agents(identities, frames)
    with board_column:
        show_messages(messages)


render_main_page2()
