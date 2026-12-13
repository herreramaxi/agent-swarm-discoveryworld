"""Live view of a run in Gradio: agent frames beside the blackboard.

Same data and layout as the Streamlit page in main_page2.py. Run it with
``uv run python -m a4ai_project.ui.main_page``, or from a notebook with
``demo = launch(prevent_thread_lock=True)``.
"""

from __future__ import annotations

import html
from pathlib import Path
from urllib.parse import quote

import gradio as gr

from a4ai_project.agents.agentic.AgentSwarm.communication.blackboard import BoardMessage
from a4ai_project.ui.board_data_manager import BACKUP_ROOT, FRAMES_ROOT, ROOT, BoardDataManager
from a4ai_project.ui.board_view import BOARD_CSS, DARK_VARS, PANEL_HEIGHT, agent_fields, messages_html, scorecard_html, stats_html

# Frames stay pixelated and letterboxed by CSS, so the viewports are not
# resampled. The .bb-* message classes come from board_view.
PAGE_CSS = BOARD_CSS + f"""
.dark {{ {DARK_VARS} }}
.bb-header {{ display: flex; align-items: center; justify-content: space-between; gap: 1rem; }}
.bb-header h2 {{ margin: 0; color: var(--bb-strong); }}
.bb-badges {{ display: flex; flex-wrap: wrap; gap: 0.4rem; }}
.bb-badge {{ display: inline-block; padding: 0.1rem 0.5rem; border-radius: 0.5rem; background: var(--bb-chip-bg); color: var(--bb-chip-text); font-size: 0.8rem; font-weight: 600; }}
.bb-caption {{ color: var(--bb-muted); font-size: 0.85rem; margin-bottom: 0.3rem; }}
.bb-panel {{ height: {PANEL_HEIGHT}px; overflow-y: auto; border: 1px solid var(--bb-border); border-radius: 0.5rem; padding: 0.6rem; }}
.bb-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.6rem; }}
.bb-card {{ border: 1px solid var(--bb-border); border-radius: 0.5rem; padding: 0.6rem; display: flex; flex-direction: column; gap: 0.35rem; background: var(--bb-surface); }}
.bb-nick {{ font-weight: 700; color: var(--bb-strong); }}
.bb-frame {{ width: 100%; aspect-ratio: 1 / 1; object-fit: contain; background: #111827; image-rendering: pixelated; border-radius: 0.25rem; cursor: zoom-in; }}
.bb-dialog {{ padding: 0; border: none; border-radius: 0.5rem; background: #111827; max-width: 92vw; max-height: 92vh; }}
.bb-dialog::backdrop {{ background: rgba(0, 0, 0, 0.7); }}
.bb-dialog-title {{ color: #e5e7eb; font-size: 0.9rem; font-weight: 600; padding: 0.4rem 0.7rem; }}
.bb-dialog img {{ display: block; width: min(88vw, 85vh); height: min(88vw, 85vh); object-fit: contain; image-rendering: pixelated; cursor: zoom-out; }}
"""

# Clicking a frame opens it in a dialog, and the dialog follows that agent's
# latest frame while it is open. The dialog lives on document.body because
# the agents HTML is replaced whenever a frame changes.
FRAME_DIALOG_JS = """
let dialog = document.querySelector('dialog.bb-dialog');
if (!dialog) {
    dialog = document.createElement('dialog');
    dialog.className = 'bb-dialog';
    dialog.innerHTML = "<div class='bb-dialog-title'></div><img>";
    dialog.addEventListener('click', () => dialog.close());
    document.body.appendChild(dialog);
}
const show = (frame) => {
    dialog.dataset.agent = frame.dataset.agent;
    dialog.querySelector('img').src = frame.src;
    dialog.querySelector('.bb-dialog-title').textContent = frame.alt;
};
element.addEventListener('click', (event) => {
    const frame = event.target.closest('.bb-frame');
    if (!frame) return;
    show(frame);
    dialog.showModal();
});
new MutationObserver(() => {
    if (!dialog.open) return;
    const frame = element.querySelector(`.bb-frame[data-agent="${dialog.dataset.agent}"]`);
    if (frame && frame.src !== dialog.querySelector('img').src) show(frame);
}).observe(element, { childList: true, subtree: true });
"""


# The board HTML is replaced when a message arrives, which resets its scroll.
# Follow the newest message while the reader is at the bottom; otherwise keep
# their place so reading older messages is not interrupted.
BOARD_SCROLL_JS = """
let stick = true;
let lastTop = 0;
element.addEventListener('scroll', (event) => {
    const panel = event.target;
    if (!panel.classList || !panel.classList.contains('bb-panel')) return;
    stick = panel.scrollHeight - panel.scrollTop - panel.clientHeight < 40;
    lastTop = panel.scrollTop;
}, true);
const follow = () => {
    const panel = element.querySelector('.bb-panel');
    if (panel) panel.scrollTop = stick ? panel.scrollHeight : lastTop;
};
new MutationObserver(follow).observe(element, { childList: true, subtree: true });
follow();
"""


def badge(text: str) -> str:
    return f"<span class='bb-badge'>{html.escape(text)}</span>"


def caption(text: str) -> str:
    return f"<div class='bb-caption'>{html.escape(text)}</div>"


def frame_url(path: Path) -> str:
    return "/gradio_api/file=" + quote(path.resolve().as_posix(), safe="/:")


def header_html(info: dict, agent_count: int, messages: list[BoardMessage], scorecard: dict | None) -> str:
    scenario = info.get("scenario") or "—"
    difficulty = info.get("difficulty") or "—"
    count = info.get("agents") or agent_count
    task = BoardDataManager.task_text(info, messages) or "No task description yet."
    stats = {"scenario": scenario, "difficulty": difficulty, "agents": count, "messages": len(messages)}
    return (
        "<div class='bb-header'><h2>Swarm Monitor</h2></div>"
        + stats_html(stats)
        + f"<div class='bb-task'>{html.escape(task)}</div>"
        + (scorecard_html(scorecard) if scorecard else "")
    )


def agent_card_html(agent_idx: int, identity: dict, frame: tuple[int, Path] | None) -> str:
    nickname, name, uuid_text = agent_fields(agent_idx, identity)
    parts = [f"<div class='bb-nick'>{html.escape(nickname)}</div>"]
    if name:
        parts.append(caption(f"name {name}"))
    parts.append(f"<div class='bb-badges'>{badge(f'idx {agent_idx}')}{badge(f'uuid {uuid_text}')}</div>")
    if frame is None:
        parts.append(caption("No frame yet."))
    else:
        step, path = frame
        parts.append(
            f"<img class='bb-frame' data-agent='{agent_idx}' src='{html.escape(frame_url(path))}' "
            f"alt='{html.escape(nickname)} step {step}'>"
        )
        parts.append(f"<div class='bb-badges'>{badge(f'step {step}')}</div>")
    parts.append(caption("Traces"))
    return f"<div class='bb-card'>{''.join(parts)}</div>"


def agents_html(identities: dict[int, dict], frames: dict[int, tuple[int, Path]]) -> str:
    agent_idxs = sorted(set(frames) | set(identities))
    if not agent_idxs:
        body = caption("No agents yet.")
    else:
        cards = "".join(
            agent_card_html(agent_idx, identities.get(agent_idx, {}), frames.get(agent_idx))
            for agent_idx in agent_idxs
        )
        body = f"<div class='bb-grid'>{cards}</div>"
    return caption("Agents") + f"<div class='bb-panel'>{body}</div>"


def board_html(messages: list[BoardMessage]) -> str:
    body = messages_html(messages) if messages else caption("No messages.")
    return caption("Blackboard") + f"<div class='bb-panel'>{body}</div>"


def render() -> tuple[str, str, str]:
    board = BoardDataManager.latest()
    frames = board.latest_agent_frames() if board else {}
    identities = board.agent_identities() if board else {}
    info = board.run_info() if board else {}
    scorecard = board.scorecard() if board else None
    messages = board.load_messages() if board else []
    return (
        header_html(info, len(frames) or len(identities), messages, scorecard),
        agents_html(identities, frames),
        board_html(messages),
    )


def refresh(previous: tuple[str, str, str] | None):
    """Replacing gr.HTML resets its scroll, so unchanged panels are skipped."""
    current = render()
    previous = previous or (None, None, None)
    updates = [gr.skip() if new == old else new for new, old in zip(current, previous)]
    return (*updates, current)


def build() -> gr.Blocks:
    with gr.Blocks(title="Blackboard", fill_height=True) as demo:
        last = gr.State(None)
        header = gr.HTML()
        with gr.Row(equal_height=False):
            with gr.Column(scale=115):
                agents = gr.HTML(js_on_load=FRAME_DIALOG_JS)
            with gr.Column(scale=100):
                board = gr.HTML(js_on_load=BOARD_SCROLL_JS)
        outputs = [header, agents, board, last]
        demo.load(refresh, inputs=last, outputs=outputs)
        gr.Timer(1.0).tick(refresh, inputs=last, outputs=outputs)
    return demo


def launch(**kwargs) -> gr.Blocks:
    demo = build()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7861,
        css=PAGE_CSS,
        theme=gr.themes.Soft(),
        allowed_paths=[str(FRAMES_ROOT), str(ROOT / "video"), str(BACKUP_ROOT)],
        **kwargs,
    )
    return demo


if __name__ == "__main__":
    launch()
