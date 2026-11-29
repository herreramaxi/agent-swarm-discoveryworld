"""HTML pieces shared by the Streamlit and Gradio boards. No UI framework here."""

from __future__ import annotations

import html
import re
from datetime import datetime

from a4ai_project.communication.blackboard import BoardMessage

PANEL_HEIGHT = 680
AUTHOR_COLORS = ("#1d4ed8", "#c2410c", "#047857", "#7e22ce", "#be123c", "#0e7490")
BLANK_NAMES = {"", "—", "-", "agent"}
MENTION = re.compile(r"@[A-Za-z0-9][A-Za-z0-9_-]*")

BOARD_CSS = """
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
"""


def agent_fields(agent_idx: int, identity: dict) -> tuple[str, str | None, str]:
    nickname = identity.get("nickname") or identity.get("name") or f"agent-{agent_idx}"
    if nickname in BLANK_NAMES:
        nickname = f"agent-{agent_idx}"
    name = str(identity.get("name") or "").strip()
    shown_name = name if name.lower() not in BLANK_NAMES and name != nickname else None
    uuid = identity.get("uuid")
    uuid_text = "—" if uuid in (None, 0, "0") else str(uuid)
    return str(nickname), shown_name, uuid_text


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
