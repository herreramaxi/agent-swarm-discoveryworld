import html
import json
import re
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image
import streamlit as st

from a4ai_project.communication.blackboard import Blackboard, BoardMessage

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env")
DB = ROOT / "notebooks" / "blackboard.sqlite"
FRAMES_ROOT = ROOT / "notebooks" / "video"
FRAME_NAME = re.compile(r"ui_agent_(\d+)_frame_(\d+)\.png$")
MENTION = re.compile(r"@[A-Za-z0-9][A-Za-z0-9_-]*")
PANEL_HEIGHT = 680
AUTHOR_COLORS = ("#1d4ed8", "#c2410c", "#047857", "#7e22ce", "#be123c", "#0e7490")
BLANK_NAMES = {"", "—", "-", "agent"}


def latest_run_dir() -> Path | None:
    run_dirs = []
    for root in (FRAMES_ROOT, ROOT / "video"):
        if root.exists():
            run_dirs.extend(path for path in root.glob("frames-thread*") if path.is_dir())
    if not run_dirs:
        return None
    return max(run_dirs, key=lambda path: path.stat().st_mtime)


def latest_agent_frames(run_dir: Path) -> dict[int, tuple[int, Path]]:
    """Each agent's latest numbered viewport in this run."""
    latest: dict[int, tuple[int, Path]] = {}
    for path in run_dir.glob("ui_agent_*_frame_*.png"):
        match = FRAME_NAME.match(path.name)
        if match is None:
            continue
        agent_idx, step = int(match.group(1)), int(match.group(2))
        current = latest.get(agent_idx)
        if current is None or step > current[0]:
            latest[agent_idx] = (step, path)
    return latest


def read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def agent_identities(run_dir: Path | None) -> dict[int, dict]:
    records = read_json(run_dir / "agents.json") if run_dir else None
    if not isinstance(records, list):
        return {}
    return {int(record["idx"]): record for record in records if "idx" in record}


def run_info(run_dir: Path | None) -> dict:
    record = read_json(run_dir / "run.json") if run_dir else None
    return record if isinstance(record, dict) else {}


def square_image(path: Path) -> Image.Image:
    """Letterbox the frame into a square without resampling its pixels."""
    frame = Image.open(path).convert("RGB")
    side = max(frame.width, frame.height)
    if frame.width == side and frame.height == side:
        return frame
    canvas = Image.new("RGB", (side, side), (17, 24, 39))
    canvas.paste(frame, ((side - frame.width) // 2, (side - frame.height) // 2))
    return canvas


def author_color(author: str) -> str:
    if author == "system":
        return "#334155"
    return AUTHOR_COLORS[sum(ord(char) for char in author) % len(AUTHOR_COLORS)]


def format_body(body: str) -> str:
    escaped = html.escape(body)
    return MENTION.sub(r'<strong class="bb-mention">\g<0></strong>', escaped)


def task_text(info: dict, messages: list[BoardMessage]) -> str:
    task = str(info.get("task") or "").strip()
    if task:
        return task
    for message in messages:
        if message.author == "system" and message.body.strip():
            return message.body.strip()
    return ""


def show_header(info: dict, agent_count: int, messages: list[BoardMessage]) -> None:
    scenario = info.get("scenario") or "—"
    difficulty = info.get("difficulty") or "—"
    count = info.get("agents") or agent_count
    task = html.escape(task_text(info, messages))
    st.markdown(
        f"""
        <div class="page-head">
          <div class="page-title">Blackboard</div>
          <div class="page-facts">
            <span><em>Scenario</em> {html.escape(str(scenario))}</span>
            <span><em>Difficulty</em> {html.escape(str(difficulty))}</span>
            <span><em>Agents</em> {html.escape(str(count))}</span>
          </div>
        </div>
        <div class="page-task">{task or "No task description yet."}</div>
        """,
        unsafe_allow_html=True,
    )


def show_agent_card(agent_idx: int, identity: dict, frame: tuple[int, Path] | None) -> None:
    nickname = identity.get("nickname") or identity.get("name") or f"agent-{agent_idx}"
    if nickname in BLANK_NAMES:
        nickname = f"agent-{agent_idx}"
    name = str(identity.get("name") or "").strip()
    show_name = name.lower() not in BLANK_NAMES and name != nickname
    uuid = identity.get("uuid")
    uuid_text = "—" if uuid in (None, 0, "0") else str(uuid)
    with st.container(border=True):
        st.markdown(f"**{nickname}**")
        if show_name:
            st.caption(f"name {name}")
        st.caption(f"idx {agent_idx} · uuid {uuid_text}")
        if frame is None:
            st.caption("No frame yet.")
        else:
            step, path = frame
            st.image(square_image(path), width="stretch", output_format="PNG")
            st.caption(f"step {step}")
        st.caption("Traces")


def show_agents(run_dir: Path | None, frames: dict[int, tuple[int, Path]]) -> None:
    identities = agent_identities(run_dir)
    agent_idxs = sorted(set(frames) | set(identities))
    st.markdown('<div class="panel-label">Agents</div>', unsafe_allow_html=True)
    with st.container(height=PANEL_HEIGHT, border=True, key="agents"):
        if not agent_idxs:
            st.caption("No agents yet.")
            return
        for start in range(0, len(agent_idxs), 2):
            row = st.columns(2, gap="small")
            for column, agent_idx in zip(row, agent_idxs[start : start + 2]):
                with column:
                    show_agent_card(agent_idx, identities.get(agent_idx, {}), frames.get(agent_idx))


def show_messages(messages: list[BoardMessage]) -> None:
    st.markdown('<div class="panel-label">Messages</div>', unsafe_allow_html=True)
    with st.container(height=PANEL_HEIGHT, border=True, key="board"):
        if not messages:
            st.caption("No messages.")
            return
        rows = []
        for message in messages:
            when = message.created_at[11:19]
            color = author_color(message.author)
            kind = " system" if message.author == "system" else ""
            rows.append(
                "<div class='bb-msg{kind}'>"
                "<div class='bb-head'>"
                "<span class='bb-dot' style='background:{color}'></span>"
                "<span class='bb-author' style='color:{color}'>{author}</span>"
                "<span class='bb-time'>{when} · #{message_id}</span>"
                "</div>"
                "<div class='bb-body'>{body}</div>"
                "</div>".format(
                    kind=kind,
                    color=color,
                    author=html.escape(message.author),
                    when=html.escape(when),
                    message_id=message.id,
                    body=format_body(message.body),
                )
            )
        st.markdown("".join(rows), unsafe_allow_html=True)


def load_messages() -> list[BoardMessage]:
    return list(reversed(Blackboard(db_path=DB).read_messages()))


@st.fragment(run_every="1s")
def load_main_page2():
    run_dir = latest_run_dir()
    frames = latest_agent_frames(run_dir) if run_dir is not None else {}
    info = run_info(run_dir)
    messages = load_messages()
    show_header(info, len(frames) or len(agent_identities(run_dir)), messages)
    agents_column, board_column = st.columns([1.15, 1], gap="medium")
    with agents_column:
        show_agents(run_dir, frames)
    with board_column:
        show_messages(messages)


st.set_page_config(page_title="Blackboard", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stHeader"] { height: 2.25rem; }
    [data-testid="stMainBlockContainer"] { padding-top: 2.6rem; padding-bottom: 0.6rem; }
    .page-head { display: flex; align-items: baseline; justify-content: space-between; gap: 1rem; margin: 0; }
    .page-title { font-size: 1.55rem; font-weight: 700; line-height: 1.1; }
    .page-facts { display: flex; flex-wrap: wrap; gap: 0.9rem; font-size: 0.95rem; color: #1f2937; }
    .page-facts em { font-style: normal; color: #6b7280; font-size: 0.72rem; letter-spacing: 0.04em; text-transform: uppercase; margin-right: 0.28rem; }
    .page-task { margin: 0.35rem 0 0.7rem; max-height: 4.4em; overflow: auto; color: #374151; font-size: 0.92rem; line-height: 1.4; }
    .panel-label { margin: 0 0 0.25rem; color: #6b7280; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; }
    .bb-msg { margin: 0 0 0.85rem; }
    .bb-msg.system { background: #f8fafc; border-radius: 8px; padding: 0.45rem 0.6rem; }
    .bb-head { display: flex; align-items: center; gap: 0.4rem; margin-bottom: 0.12rem; }
    .bb-dot { width: 0.55rem; height: 0.55rem; border-radius: 999px; flex: none; }
    .bb-author { font-weight: 700; font-size: 0.95rem; }
    .bb-time { color: #6b7280; font-size: 0.78rem; }
    .bb-body { font-size: 0.98rem; line-height: 1.4; white-space: pre-wrap; }
    .bb-mention { font-weight: 700; color: #1d4ed8; }
    [data-testid="stImage"] img { image-rendering: pixelated; }
    </style>
    """,
    unsafe_allow_html=True,
)
load_main_page2()
