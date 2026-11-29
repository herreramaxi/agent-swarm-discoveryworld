"""Reads the latest run folder and the blackboard. No widgets live here."""

from __future__ import annotations

import json
import re
from pathlib import Path

from dotenv import load_dotenv

from a4ai_project.communication.blackboard import Blackboard, BoardMessage

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env")

DB = ROOT / "notebooks" / "blackboard.sqlite"
FRAMES_ROOT = ROOT / "notebooks" / "video"
FRAME_NAME = re.compile(r"ui_agent_(\d+)_frame_(\d+)\.png$")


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


def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def agent_identities(run_dir: Path | None) -> dict[int, dict]:
    records = _read_json(run_dir / "agents.json") if run_dir else None
    if not isinstance(records, list):
        return {}
    return {int(record["idx"]): record for record in records if "idx" in record}


def run_info(run_dir: Path | None) -> dict:
    record = _read_json(run_dir / "run.json") if run_dir else None
    return record if isinstance(record, dict) else {}


def task_text(info: dict, messages: list[BoardMessage]) -> str:
    task = str(info.get("task") or "").strip()
    if task:
        return task
    for message in messages:
        if message.author == "system" and message.body.strip():
            return message.body.strip()
    return ""


def load_messages() -> list[BoardMessage]:
    # read_messages returns newest first. The board shows the oldest at the top.
    return list(reversed(Blackboard(db_path=DB).read_messages()))
