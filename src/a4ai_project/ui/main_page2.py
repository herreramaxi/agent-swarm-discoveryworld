"""Live view of a run: agent frames beside the blackboard.

The message list stays HTML. Several authors share one compact column, and a
chat bubble per row was too tall for that. Everything else is Streamlit layout.
"""

from __future__ import annotations

import html
import re
from datetime import datetime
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

PANEL_HEIGHT = 680
AUTHOR_COLORS = ("#1d4ed8", "#c2410c", "#047857", "#7e22ce", "#be123c", "#0e7490")
BLANK_NAMES = {"", "—", "-", "agent"}
MENTION = re.compile(r"@[A-Za-z0-9][A-Za-z0-9_-]*")

# The header rule keeps the first row under Streamlit's toolbar. The message
# classes belong to the HTML list. Frames stay pixelated so the viewports
# are not resampled by the browser.
PAGE_CSS = """
<style>
[data-testid="stHeader"] { height: 2.25rem; }
[data-testid="stMainBlockContainer"] { padding-top: 2.6rem; padding-bottom: 0.6rem; }
.bb-day { margin: 0.85rem 0 0.2rem; text-align: center; color: #9ca3af; font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; }
.bb-sep { height: 1px; margin: 0.15rem 0; background: #c5ccd6; }
.bb-msg { margin: 0; padding: 0.7rem 0.1rem; }
.bb-msg.system { background: #f8fafc; border-radius: 8px; padding: 0.55rem 0.6rem; }
.bb-head { display: flex; align-items: center; gap: 0.4rem; margin-bottom: 0.12rem; }
.bb-dot { width: 0.55rem; height: 0.55rem; border-radius: 999px; flex: none; }
.bb-author { font-weight: 700; font-size: 0.95rem; }
.bb-time { color: #6b7280; font-size: 0.78rem; }
.bb-body { font-size: 0.98rem; line-height: 1.4; white-space: pre-wrap; }
.bb-mention { font-weight: 700; color: #1d4ed8; }
[data-testid="stImage"] img { image-rendering: pixelated; }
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


def agent_fields(agent_idx: int, identity: dict) -> tuple[str, str | None, str]:
    nickname = identity.get("nickname") or identity.get("name") or f"agent-{agent_idx}"
    if nickname in BLANK_NAMES:
        nickname = f"agent-{agent_idx}"
    name = str(identity.get("name") or "").strip()
    shown_name = name if name.lower() not in BLANK_NAMES and name != nickname else None
    uuid = identity.get("uuid")
    uuid_text = "—" if uuid in (None, 0, "0") else str(uuid)
    return str(nickname), shown_name, uuid_text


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


def author_color(author: str) -> str:
    if author == "system":
        return "#334155"
    return AUTHOR_COLORS[sum(ord(char) for char in author) % len(AUTHOR_COLORS)]


def format_body(body: str) -> str:
    escaped = html.escape(body)
    return MENTION.sub(r'<strong class="bb-mention">\g<0></strong>', escaped)


def message_day(created_at: str) -> str | None:
    try:
        when = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    weekday = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")[when.weekday()]
    month = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")[when.month - 1]
    return f"{weekday}, {month} {when.day}"


def message_html(message: BoardMessage) -> str:
    when = message.created_at[11:19]
    kind = " system" if message.author == "system" else ""
    color = author_color(message.author)
    return (
        f"<div class='bb-msg{kind}'>"
        "<div class='bb-head'>"
        f"<span class='bb-dot' style='background:{color}'></span>"
        f"<span class='bb-author' style='color:{color}'>{html.escape(message.author)}</span>"
        f"<span class='bb-time'>{html.escape(when)} · #{message.id}</span>"
        "</div>"
        f"<div class='bb-body'>{format_body(message.body)}</div>"
        "</div>"
    )


def messages_html(messages: list[BoardMessage]) -> str:
    parts: list[str] = []
    previous_day = None
    for message in messages:
        day = message_day(message.created_at)
        if day and day != previous_day:
            parts.append(f"<div class='bb-day'>{html.escape(day)}</div>")
            previous_day = day
        elif parts:
            parts.append("<div class='bb-sep'></div>")
        parts.append(message_html(message))
    return f"<div class='bb-list'>{''.join(parts)}</div>"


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
