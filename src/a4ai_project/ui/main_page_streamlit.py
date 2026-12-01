"""Live view of a run: agent frames beside the blackboard.

The message list stays HTML. Several authors share one compact column, and a
chat bubble per row was too tall for that. Everything else is Streamlit layout.
The thread-folder dropdown chooses which run is on screen. The status API
keeps that folder live while the runner is serving it. Every other folder,
and the chosen folder after the API stops, is read from disk.
"""

from __future__ import annotations

import html
from io import BytesIO
from pathlib import Path

from PIL import Image
import requests
import streamlit as st

from a4ai_project.agents.agentic.AgentSwarm.communication.blackboard import BoardMessage
from a4ai_project.ui.board_data_manager import BoardDataManager
from a4ai_project.ui.board_view import BOARD_CSS, DARK_VARS, PANEL_HEIGHT, agent_fields, messages_html, scorecard_html, stats_html

STATUS_API = "http://127.0.0.1:8082"

# The header rule keeps the first row under Streamlit's toolbar. The message
# classes belong to the HTML list. Frames stay pixelated so the viewports
# are not resampled by the browser.
PAGE_CSS = f"""
<style>
[data-testid="stHeader"], [data-testid="stToolbar"] {{ height: 2rem !important; min-height: 2rem !important; }}
[data-testid="stToolbar"] button {{ padding-top: 0; padding-bottom: 0; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 2.1rem; padding-bottom: 0.6rem; }}
[data-testid="stMainBlockContainer"] h2 {{ padding: 0; margin: 0; line-height: 1.15; }}
[data-testid="stHeading"] [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}
[data-testid="stElementContainer"]:has(> [data-testid="stHeading"]) {{ margin-bottom: -12px; }}
{BOARD_CSS}
[data-testid="stImage"] img {{ image-rendering: pixelated; }}
[data-testid="stFullScreenFrame"]:has(button[aria-label="Close fullscreen"]) [data-testid="stImage"] {{
    width: auto !important;
    max-width: none !important;
}}
[data-testid="stFullScreenFrame"]:has(button[aria-label="Close fullscreen"]) [data-testid="stImage"] img {{
    width: min(92vw, 92vh) !important;
    height: auto !important;
    max-width: none !important;
    max-height: calc(100vh - 4.5rem) !important;
    object-fit: contain !important;
    image-rendering: pixelated !important;
}}
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-shared_map) > [data-testid="stColumn"]:first-child {{
    flex: 3 1 0 !important;
    width: auto !important;
    min-width: 0 !important;
    max-width: none !important;
}}
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-shared_map) > [data-testid="stColumn"]:last-child {{
    flex: 2 1 0 !important;
    width: auto !important;
    min-width: 0 !important;
    max-width: none !important;
}}
[data-testid="stLayoutWrapper"]:has(> .st-key-board) {{
    height: max(280px, calc(100vh - var(--bb-board-top, 320px) - 16px)) !important;
    flex: 0 0 auto !important;
}}
[data-testid="stLayoutWrapper"]:has(> .st-key-stage) {{
    height: max(280px, calc(100vh - var(--bb-stage-top, 320px) - 16px)) !important;
    flex: 0 0 auto !important;
}}
.st-key-board, .st-key-stage {{ height: 100% !important; overflow: auto !important; }}
[data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > script) {{ display: none; }}
.st-key-board [data-testid="stMarkdownContainer"] {{ font-size: inherit; }}
.st-key-run_stats .bb-stats {{ margin: 0.15rem 0; }}
.st-key-thread_folder {{ margin-bottom: 0; }}
.st-key-shared_map [data-testid="stImage"],
.st-key-shared_map [data-testid="stImage"] img {{
    width: auto !important;
    height: auto !important;
    max-width: calc(100vh - var(--bb-stage-top, 320px) - 120px) !important;
    max-height: calc(100vh - var(--bb-stage-top, 320px) - 120px) !important;
    object-fit: contain;
    background: #111827;
}}
</style>
"""

# The map-and-agents panel and the blackboard each fill the first screen.
# Their tops move with the heading, so the offset is measured.
FIT_PANELS_JS = """
<script>
if (!window.bbFitPanels) {
  window.bbFitPanels = setInterval(() => {
    const scroller = document.querySelector('[data-testid="stMain"]');
    const scroll = scroller ? scroller.scrollTop : 0;
    const place = (selector, variable) => {
      const panel = document.querySelector(selector);
      if (!panel || !panel.parentElement) return;
      const top = panel.parentElement.getBoundingClientRect().top + scroll;
      document.documentElement.style.setProperty(variable, Math.round(top) + 'px');
    };
    place('.st-key-board', '--bb-board-top');
    place('.st-key-stage', '--bb-stage-top');
  }, 500);
}
</script>
"""

st.set_page_config(page_title="Swarm Monitor", layout="wide")
st.markdown(PAGE_CSS, unsafe_allow_html=True)
st.html(FIT_PANELS_JS, unsafe_allow_javascript=True)
if st.context.theme.type == "dark":
    st.markdown(f"<style>:root {{ {DARK_VARS} }}</style>", unsafe_allow_html=True)


# API ------------------------------------------------------------------------


def fetch_json(path: str):
    """GET JSON from the runner API, or None if the run is not up."""
    try:
        response = requests.get(f"{STATUS_API}{path}", timeout=0.5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


# Streamlit bilinear-shrinks anything wider than this before the browser sees it.
STREAMLIT_IMAGE_LIMIT = 1460


def square_image(frame: Image.Image) -> Image.Image:
    """Letterbox the frame into a square without smoothing its pixels."""
    side = max(frame.width, frame.height)
    if frame.width != side or frame.height != side:
        canvas = Image.new("RGB", (side, side), (17, 24, 39))
        canvas.paste(frame, ((side - frame.width) // 2, (side - frame.height) // 2))
        frame = canvas
    if frame.width > STREAMLIT_IMAGE_LIMIT:
        frame = frame.resize(
            (STREAMLIT_IMAGE_LIMIT, STREAMLIT_IMAGE_LIMIT),
            Image.Resampling.NEAREST,
        )
    return frame


def fetch_frame(agent_idx: int, step: int, path: Path | None = None) -> tuple[int, Image.Image] | None:
    """Viewport for one agent. Reuses the cached image until that file's step changes."""
    cache = st.session_state.setdefault("agent_frames", {})
    token = (step, path.name if path is not None else "")
    cached = cache.get(agent_idx)
    if isinstance(cached, tuple) and len(cached) == 3 and cached[0] == token:
        return cached[1], cached[2]

    image = _open_frame(path) if path is not None else _download_frame(agent_idx)
    if image is None:
        if isinstance(cached, tuple) and len(cached) == 3:
            return cached[1], cached[2]
        return None
    frame = (token, step, square_image(image))
    cache[agent_idx] = frame
    return step, frame[2]


def _open_frame(path: Path) -> Image.Image | None:
    try:
        return Image.open(path).convert("RGB")
    except (OSError, ValueError):
        return None


def _download_frame(agent_idx: int) -> Image.Image | None:
    try:
        response = requests.get(f"{STATUS_API}/frames/{agent_idx}", timeout=0.5)
        response.raise_for_status()
        if "image" not in response.headers.get("content-type", ""):
            return None
        return Image.open(BytesIO(response.content)).convert("RGB")
    except (requests.RequestException, OSError, ValueError):
        return None


def messages_from_api(payload) -> list[BoardMessage]:
    if not isinstance(payload, list):
        return []
    messages = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        messages.append(
            BoardMessage(
                id=int(item["id"]),
                author=str(item.get("author") or ""),
                body=str(item.get("body") or ""),
                created_at=str(item.get("created_at") or ""),
            )
        )
    return messages


def identities_from_api(payload) -> dict[int, dict]:
    if not isinstance(payload, list):
        return {}
    identities = {}
    for item in payload:
        if not isinstance(item, dict) or "idx" not in item:
            continue
        identities[int(item["idx"])] = item
    return identities


def frames_index_from_api(payload) -> dict[int, int]:
    if not isinstance(payload, dict):
        return {}
    frames = {}
    for key, step in payload.items():
        try:
            frames[int(key)] = int(step)
        except (TypeError, ValueError):
            continue
    return frames


_EMPTY_BOARD = ({}, {}, {}, {}, None, [])


def folder_key(path: Path | str) -> str:
    return str(Path(path).resolve())


def view_from_board(board: BoardDataManager):
    """One run folder: run.json, agents, frames, scorecard, and the blackboard."""
    frames = board.latest_agent_frames()
    info = dict(board.run_info())
    info["threadFolder"] = folder_key(board.frame_dir)
    if info.get("currentStep") is None and frames:
        info["currentStep"] = max(step for step, _path in frames.values())
    return (
        info,
        board.agent_identities(),
        {agent_idx: step for agent_idx, (step, _path) in frames.items()},
        {agent_idx: path for agent_idx, (_step, path) in frames.items()},
        board.scorecard(),
        board.load_messages(),
    )


def view_from_api(info: dict):
    scorecard = fetch_json("/scorecards")
    if not isinstance(scorecard, dict):
        scorecard = None
    info = dict(info)
    folder = info.get("threadFolder")
    if folder:
        info["threadFolder"] = folder_key(folder)
        frames = BoardDataManager(folder).latest_agent_frames()
        frame_steps = {agent_idx: step for agent_idx, (step, _path) in frames.items()}
        frame_paths = {agent_idx: path for agent_idx, (_step, path) in frames.items()}
    else:
        frame_steps = frames_index_from_api(fetch_json("/frames"))
        frame_paths = {}
    return (
        info,
        identities_from_api(fetch_json("/agents")),
        frame_steps,
        frame_paths,
        scorecard,
        messages_from_api(fetch_json("/messages")),
    )


def folder_is_live(live_info: dict, selected: Path) -> bool:
    """The status API serves this folder when its path or run id matches."""
    folder = live_info.get("threadFolder")
    if folder and folder_key(folder) == folder_key(selected):
        return True
    live_run = live_info.get("runId")
    if not live_run:
        return False
    return BoardDataManager(selected).run_info().get("runId") == live_run


def load_board(selected: Path | None, live_info: dict | None):
    """Live status API for the folder it is serving, otherwise that folder on disk."""
    if selected is not None and live_info is not None and folder_is_live(live_info, selected):
        view = view_from_api(live_info)
        st.session_state["last_live"] = view
        return view

    if selected is None:
        return _EMPTY_BOARD

    info, identities, steps, paths, scorecard, messages = view_from_board(BoardDataManager(selected))
    last = st.session_state.get("last_live")
    same_run = (
        isinstance(last, tuple)
        and info.get("runId")
        and info.get("runId") == last[0].get("runId")
        and info.get("threadFolder")
        and folder_key(info["threadFolder"]) == folder_key(last[0].get("threadFolder") or "")
    )
    # A failed poll mid-episode has not written the final step or scorecard yet.
    if same_run and live_info is None:
        if info.get("currentStep") is None and last[0].get("currentStep") is not None:
            info = dict(info)
            info["currentStep"] = last[0]["currentStep"]
        if scorecard is None:
            scorecard = last[4]
    return info, identities, steps, paths, scorecard, messages


def thread_folder_labels(folders: list[Path]) -> dict[str, str]:
    counts: dict[str, int] = {}
    for path in folders:
        counts[path.name] = counts.get(path.name, 0) + 1
    labels = {}
    for path in folders:
        scenario = str(BoardDataManager(path).run_info().get("scenario") or "").strip()
        name = path.name if counts[path.name] == 1 else f"{path.parent.name}/{path.name}"
        labels[folder_key(path)] = f"{name} · {scenario}" if scenario else name
    return labels


def default_thread_folder(folders: list[Path]) -> str:
    """The folder the runner is serving, or the newest folder before the first choice."""
    keys = {folder_key(path) for path in folders}
    live = fetch_json("/run")
    if isinstance(live, dict) and live.get("threadFolder"):
        key = folder_key(live["threadFolder"])
        if key in keys:
            return key
    newest = max(folders, key=lambda path: path.stat().st_mtime)
    return folder_key(newest)


def show_thread_picker() -> Path | None:
    """Dropdown of thread folders. It lives outside the 1s fragment so it stays open."""
    folders = BoardDataManager.list_runs()
    st.session_state["known_thread_folders"] = tuple(sorted(folder_key(path) for path in folders))
    if not folders:
        st.caption("No thread folders yet.")
        return None
    labels = thread_folder_labels(folders)
    options = list(labels)
    if st.session_state.get("thread_folder") not in options:
        st.session_state["thread_folder"] = default_thread_folder(folders)
    chosen = st.selectbox(
        "Thread folder",
        options,
        format_func=lambda value: labels.get(value, Path(value).name),
        key="thread_folder",
        label_visibility="collapsed",
    )
    return Path(chosen)


def bind_run(info: dict) -> None:
    """Cached frames belong to one episode. A new folder or run id drops them."""
    run_id = f"{info.get('threadFolder') or ''}:{info.get('runId') or ''}"
    if st.session_state.get("run_id") == run_id:
        return
    st.session_state["run_id"] = run_id
    st.session_state["agent_frames"] = {}
    st.session_state.pop("shared_frame", None)


# Header ---------------------------------------------------------------------


def stats_for(info: dict, agent_count: int, messages: list[BoardMessage]) -> dict[str, object]:
    scenario = info.get("scenario") or "—"
    difficulty = info.get("difficulty") or "—"
    count = info.get("agents") or agent_count
    current_step = info.get("currentStep")
    max_steps = info.get("numSteps")
    if current_step is None and max_steps is None:
        step_text = "—"
    elif max_steps is None:
        step_text = str(current_step)
    else:
        step_text = f"{current_step if current_step is not None else 0}/{max_steps}"
    return {
        "scenario": scenario,
        "difficulty": difficulty,
        "agents": count,
        "step": step_text,
        "messages": len(messages),
    }


def shared_map(thread_folder: str | None) -> tuple[int, Image.Image] | None:
    """Latest whole-map frame for this thread folder."""
    if not thread_folder:
        return None
    found = BoardDataManager(thread_folder).latest_shared_frame()
    if found is None:
        return None
    step, path = found
    cached = st.session_state.get("shared_frame")
    if isinstance(cached, tuple) and cached[0] == thread_folder and cached[1] == step:
        return step, cached[2]
    try:
        image = Image.open(path).convert("RGB")
    except (OSError, ValueError):
        return None
    st.session_state["shared_frame"] = (thread_folder, step, image)
    return step, image


def show_shared_map(thread_folder: str | None) -> None:
    frame = shared_map(thread_folder)
    with st.container(key="shared_map", gap="small"):
        st.caption("Live shared map")
        if frame is None:
            st.caption("No shared map yet.")
            return
        step, image = frame
        st.image(image, output_format="PNG")
        st.badge(f"step {step}", color="gray")


def show_task(info: dict, messages: list[BoardMessage], scorecard: dict | None) -> None:
    task = BoardDataManager.task_text(info, messages) or "No task description yet."
    st.markdown(
        f"<div class='bb-task'>{html.escape(task)}</div>"
        + (scorecard_html(scorecard) if scorecard else ""),
        unsafe_allow_html=True,
    )


# Agents ---------------------------------------------------------------------


def show_agent_card(agent_idx: int, identity: dict, frame: tuple[int, Image.Image] | None) -> None:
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
            step, image = frame
            st.image(image, width="stretch", output_format="PNG")
            st.badge(f"step {step}", color="gray")
        st.caption("Traces")


def show_agents(
    identities: dict[int, dict],
    frame_steps: dict[int, int],
    frame_paths: dict[int, Path] | None = None,
) -> None:
    frame_paths = frame_paths or {}
    agent_idxs = sorted(set(frame_steps) | set(identities))
    with st.container(gap="small"):
        st.caption("Agents")
        with st.container(border=True, key="agents"):
            if not agent_idxs:
                st.caption("No agents yet.")
                return
            for start in range(0, len(agent_idxs), 2):
                row = st.columns(2, gap="small")
                for column, agent_idx in zip(row, agent_idxs[start : start + 2]):
                    with column:
                        step = frame_steps.get(agent_idx)
                        show_agent_card(
                            agent_idx,
                            identities.get(agent_idx, {}),
                            fetch_frame(agent_idx, step, frame_paths.get(agent_idx)) if step is not None else None,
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


def read_selected(thread_folder: str | None):
    found = tuple(sorted(folder_key(path) for path in BoardDataManager.list_runs()))
    if found != st.session_state.get("known_thread_folders"):
        st.rerun()
    selected = Path(thread_folder) if thread_folder else None
    if selected is not None and folder_key(selected) not in found:
        st.rerun()
    live_info = fetch_json("/run")
    if not isinstance(live_info, dict):
        live_info = None
    return load_board(selected, live_info)


@st.fragment(run_every="1s")
def render_stats(thread_folder: str | None) -> None:
    info, identities, _, _, _, messages = read_selected(thread_folder)
    with st.container(key="run_stats"):
        st.markdown(stats_html(stats_for(info, len(identities), messages)), unsafe_allow_html=True)


@st.fragment(run_every="1s")
def render_main_page2(thread_folder: str | None) -> None:
    info, identities, frame_steps, frame_paths, scorecard, messages = read_selected(thread_folder)
    bind_run(info)
    show_task(info, messages, scorecard)
    map_column, board_column = st.columns([3, 2], gap="medium")
    with map_column:
        with st.container(height=PANEL_HEIGHT, border=True, key="stage"):
            show_shared_map(thread_folder)
            show_agents(identities, frame_steps, frame_paths)
    with board_column:
        show_messages(messages)


st.header("Swarm Monitor", anchor=False)
stats_col, picker_col = st.columns([4.2, 1.8], vertical_alignment="center", gap="medium")
with picker_col:
    selected_folder = show_thread_picker()
folder_arg = None if selected_folder is None else folder_key(selected_folder)
with stats_col:
    render_stats(folder_arg)
render_main_page2(folder_arg)
