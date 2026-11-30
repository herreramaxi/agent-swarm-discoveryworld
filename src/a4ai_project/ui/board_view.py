"""HTML pieces shared by the Streamlit and Gradio boards. No UI framework here."""

from __future__ import annotations

import html
import re
from datetime import datetime

from a4ai_project.agents.agentic.AgentSwarm.communication.blackboard import BoardMessage

PANEL_HEIGHT = 680
AUTHOR_COLOR_COUNT = 6
BLANK_NAMES = {"", "—", "-", "agent"}
MENTION = re.compile(r"@[A-Za-z0-9][A-Za-z0-9_-]*")

# Every colour is a variable so one rule set serves both themes. Each page
# decides where the dark set applies: Gradio under `.dark`, Streamlit on
# `:root` when its theme is dark.
LIGHT_VARS = """
--bb-text: #1f2937; --bb-strong: #0f172a; --bb-task: #4b5563; --bb-muted: #6b7280; --bb-faint: #9ca3af;
--bb-border: #e5e7eb; --bb-border-soft: #f1f5f9; --bb-sep: #c5ccd6; --bb-stats-sep: #cbd5e1;
--bb-surface: #ffffff; --bb-surface-alt: #f8fafc; --bb-chip-bg: #f1f5f9; --bb-chip-text: #475569;
--bb-toggle-border: #cbd5e1; --bb-toggle-hover: #64748b; --bb-mention: #1d4ed8; --bb-value: #2563eb;
--bb-done-bg: #ecfdf5; --bb-done-border: #a7f3d0; --bb-done-text: #065f46;
--bb-author-system: #334155; --bb-author-0: #1d4ed8; --bb-author-1: #c2410c; --bb-author-2: #047857;
--bb-author-3: #7e22ce; --bb-author-4: #be123c; --bb-author-5: #0e7490;
"""
DARK_VARS = """
--bb-text: #e5e7eb; --bb-strong: #f8fafc; --bb-task: #cbd5e1; --bb-muted: #9ca3af; --bb-faint: #6b7280;
--bb-border: rgba(255, 255, 255, 0.16); --bb-border-soft: rgba(255, 255, 255, 0.06); --bb-sep: rgba(255, 255, 255, 0.16); --bb-stats-sep: rgba(255, 255, 255, 0.25);
--bb-surface: rgba(255, 255, 255, 0.03); --bb-surface-alt: rgba(255, 255, 255, 0.07); --bb-chip-bg: rgba(255, 255, 255, 0.08); --bb-chip-text: #cbd5e1;
--bb-toggle-border: #475569; --bb-toggle-hover: #94a3b8; --bb-mention: #93c5fd; --bb-value: #60a5fa;
--bb-done-bg: rgba(16, 185, 129, 0.14); --bb-done-border: rgba(52, 211, 153, 0.4); --bb-done-text: #6ee7b7;
--bb-author-system: #cbd5e1; --bb-author-0: #60a5fa; --bb-author-1: #fb923c; --bb-author-2: #34d399;
--bb-author-3: #c084fc; --bb-author-4: #fb7185; --bb-author-5: #22d3ee;
"""

BOARD_CSS = """
:root { """ + LIGHT_VARS + """ }
.bb-day { margin: 0.6rem 0 0.2rem; text-align: center; color: var(--bb-faint); font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; }
.bb-sep { height: 1px; margin: 0; background: var(--bb-border-soft); }
.bb-msg { margin: 0; padding: 0.4rem 0.1rem; }
.bb-msg.system { background: var(--bb-surface-alt); border-radius: 8px; padding: 0.4rem 0.6rem; }
.bb-head { display: flex; align-items: center; gap: 0.4rem; margin-bottom: 0.05rem; }
.bb-dot { width: 0.5rem; height: 0.5rem; border-radius: 999px; flex: none; }
.bb-author { font-weight: 700; font-size: 0.85rem; }
.bb-time { color: var(--bb-muted); font-size: 0.72rem; }
.bb-body { color: var(--bb-text); font-size: 0.88rem; line-height: 1.4; white-space: pre-wrap; }
.bb-mention { font-weight: 700; color: var(--bb-mention); }
.bb-stats { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.5rem; margin: 0.15rem 0 0.45rem; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.8rem; color: var(--bb-muted); }
.bb-stats b { color: var(--bb-value); font-weight: 700; }
.bb-stats-sep { color: var(--bb-stats-sep); }
.bb-task { max-height: 90px; overflow-y: auto; color: var(--bb-task); font-size: 1rem; line-height: 1.45; }
.bb-scorebox { margin: 0.4rem 0 0.6rem; border: 1px solid var(--bb-border); border-radius: 0.5rem; background: var(--bb-surface); font-family: inherit; color: var(--bb-text); }
.bb-scorebox > summary { list-style: none; cursor: pointer; border-radius: 0.5rem; }
.bb-scorebox > summary::-webkit-details-marker { display: none; }
.bb-scorebox > summary:hover { background: var(--bb-surface-alt); }
.bb-score { display: flex; flex-wrap: wrap; align-items: center; gap: 0.35rem; padding: 0.4rem 0.6rem; font-size: 0.78rem; }
.bb-score-status { padding: 0.1rem 0.55rem; border-radius: 999px; font-weight: 700; color: #fff; }
.bb-score-status.solved { background: #047857; }
.bb-score-status.failed { background: #be123c; }
.bb-score-status.open { background: #b45309; }
.bb-crit { padding: 0.1rem 0.45rem; border-radius: 0.4rem; border: 1px solid var(--bb-border); background: var(--bb-chip-bg); color: var(--bb-chip-text); }
.bb-crit.done { background: var(--bb-done-bg); border-color: var(--bb-done-border); color: var(--bb-done-text); }
.bb-score .bb-stats { margin: 0 0.3rem 0 0; }
.bb-score-toggle { margin-left: auto; padding: 0.15rem 0.6rem; border: 1px solid var(--bb-toggle-border); border-radius: 999px; color: var(--bb-text); font-weight: 600; white-space: nowrap; }
.bb-score-toggle::after { content: "Show details ▾"; }
.bb-scorebox[open] .bb-score-toggle::after { content: "Hide details ▴"; }
.bb-scorebox > summary:hover .bb-score-toggle { border-color: var(--bb-toggle-hover); background: var(--bb-surface); }
.bb-score-body { border-top: 1px solid var(--bb-border); padding: 0.3rem 0.6rem 0.5rem; font-size: 0.95rem; line-height: 1.4; }
.bb-score-body :is(table, th, td, h4, ul, li) { font-family: inherit; line-height: inherit; }
.bb-scorebox .bb-score-body table { width: 100%; border-collapse: collapse; border: 0; margin: 0.2rem 0; font-size: inherit; }
.bb-scorebox .bb-score-body tr { border: 0; }
.bb-scorebox .bb-score-body th { text-align: left; color: var(--bb-muted); font-size: 0.85rem; font-weight: 600; border: 0; border-bottom: 1px solid var(--bb-border); padding: 0.2rem 0.4rem; background: none; }
.bb-scorebox .bb-score-body td { color: var(--bb-text); font-size: inherit; vertical-align: top; border: 0; border-bottom: 1px solid var(--bb-border-soft); padding: 0.3rem 0.4rem; background: none; }
.bb-scorebox .bb-score-body tr:last-child td { border-bottom: 0; }
.bb-score-body h4 { margin: 0.5rem 0 0.15rem; color: var(--bb-muted); font-size: 0.85rem; font-weight: 600; }
.bb-score-body ul { margin: 0; padding-left: 1.1rem; }
.bb-score-body li { font-size: inherit; }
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
        return "var(--bb-author-system)"
    return f"var(--bb-author-{sum(ord(char) for char in author) % AUTHOR_COLOR_COUNT})"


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


def stats_html(stats: dict[str, object]) -> str:
    """A single `label: value | label: value` line under the page title."""
    items = [
        f"<span>{html.escape(label)}: <b>{html.escape(str(value))}</b></span>"
        for label, value in stats.items()
    ]
    separator = "<span class='bb-stats-sep'>|</span>"
    return f"<div class='bb-stats'>{separator.join(items)}</div>"


def scorecard_html(card: dict) -> str:
    """A score bar that expands in place: outcome, totals and item chips, then the full scorecard below."""
    if card.get("completedSuccessfully"):
        status, kind = "Solved", "solved"
    elif card.get("completed"):
        status, kind = "Failed", "failed"
    else:
        status, kind = "Not completed", "open"
    items = card.get("scoreCard", [])
    normalized = card.get("scoreNormalized")
    stats = {
        "task": card.get("taskName") or "—",
        "score": f"{card.get('score', 0)}/{card.get('maxScore', 0)}",
        "normalized": f"{normalized:.2f}" if isinstance(normalized, (int, float)) else "—",
        "items done": f"{sum(1 for item in items if item.get('completed'))}/{len(items)}",
    }
    parts = [
        f"<span class='bb-score-status {kind}'>{status}</span>",
        stats_html(stats),
    ]
    for item in items:
        done = item.get("completed")
        parts.append(
            f"<span class='bb-crit{' done' if done else ''}'>"
            f"{'✓' if done else '○'} {html.escape(str(item.get('name', '')))} "
            f"{item.get('score', 0)}/{item.get('maxScore', 0)}</span>"
        )
    parts.append("<span class='bb-score-toggle'></span>")
    return (
        "<details class='bb-scorebox'>"
        f"<summary><div class='bb-score'>{''.join(parts)}</div></summary>"
        f"<div class='bb-score-body'>{scorecard_details_html(card)}</div>"
        "</details>"
    )


def scorecard_details_html(card: dict) -> str:
    """Per-item descriptions and notes, then the critical hypotheses and questions."""
    rows = "".join(
        "<tr>"
        f"<td>{'✓' if item.get('completed') else '○'} {html.escape(str(item.get('name', '')))}</td>"
        f"<td>{item.get('score', 0)}/{item.get('maxScore', 0)}</td>"
        f"<td>{html.escape(str(item.get('description') or ''))}</td>"
        f"<td>{html.escape(str(item.get('associatedNotes') or ''))}</td>"
        "</tr>"
        for item in card.get("scoreCard", [])
    )
    parts = [
        "<table><tr><th>Item</th><th>Score</th><th>Description</th><th>Notes</th></tr>"
        f"{rows}</table>"
    ]
    for title, key in (("Critical hypotheses", "criticalHypotheses"), ("Critical questions", "criticalQuestions")):
        entries = card.get(key) or []
        if entries:
            bullets = "".join(f"<li>{html.escape(str(entry))}</li>" for entry in entries)
            parts.append(f"<h4>{title}</h4><ul>{bullets}</ul>")
    return "".join(parts)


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
