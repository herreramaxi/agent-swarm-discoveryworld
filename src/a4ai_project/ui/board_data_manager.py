"""Reads the latest run folder and the blackboard. No widgets live here."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import time
from pathlib import Path

from dotenv import load_dotenv

from a4ai_project.agents.agentic.AgentSwarm.communication.blackboard import Blackboard, BoardMessage

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env")

FRAMES_ROOT = ROOT / "notebooks" / "video"
BACKUP_ROOT = ROOT / "backup"
FRAME_NAME = re.compile(r"ui_agent_(\d+)_frame_(\d+)\.png$")
SHARED_FRAME_NAME = re.compile(r"shared_world_frame_(\d+)\.png$")
THREAD_FOLDER_NAME = re.compile(r"^frames-thread")

@dataclass
class BoardDataManager:
    frame_dir: Path
    _agents_path: Path = field(init=False)
    _run_path: Path = field(init=False)
    _scorecard_path: Path = field(init=False)
    _blackboard_path: Path = field(init=False)
    
    def __post_init__(self):       
        self.frame_dir = Path(self.frame_dir)
        self._agents_path = self.frame_dir / "agents.json"
        self._run_path = self.frame_dir / "run.json"
        self._scorecard_path = self.frame_dir / "scorecard.json"
        self._blackboard_path = self.frame_dir / "blackboard.sqlite"
        
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        
        
    def save_task_info(self, scenarioName, difficultyStr, numUserAgents, task_description, numSteps: int | None = None):
       payload = {
            "scenario": scenarioName,
            "difficulty": difficultyStr,
            "agents": numUserAgents,
            "task": task_description,
       }
       if numSteps is not None:
           payload["numSteps"] = numSteps
       payload["runId"] = str(time.time_ns())
       self._run_path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
        )

    def save_current_step(self, current_step: int) -> None:
        """Keep the world step in run.json once the episode has finished."""
        info = self.run_info()
        info["currentStep"] = int(current_step)
        self._run_path.write_text(
            json.dumps(info, ensure_ascii=False),
            encoding="utf-8",
        )

    def save_task_scorecard(self, scorecard):
        """Write the final task scorecard to the run's frame directory."""
        
        self._scorecard_path.write_text(
            json.dumps(scorecard, ensure_ascii=False, indent=4, sort_keys=True),
            encoding="utf-8",
        )
        
    def save_agents_info(self, agents: list):
        print("agent_runner - path: " + str(self._agents_path))
    
        records = []
        for agent in agents:
            record = {
                        "idx": agent.agent_idx,                             
                        "nickname": agent.agent_nickname,
                        "uuid": agent.uuid,
                    }
            records.append(record)
        
        self._agents_path.write_text(json.dumps(records), encoding="utf-8")        

    @classmethod
    def run_roots(cls) -> list[Path]:
        """Live frame roots plus the archived ``backup/`` tree when present."""
        roots = [FRAMES_ROOT, ROOT / "video"]
        if BACKUP_ROOT.exists():
            roots.append(BACKUP_ROOT)
        return roots

    @classmethod
    def list_runs(cls) -> list[Path]:
        """Thread run folders from live video dirs and ``backup/`` archives."""
        found: set[Path] = set()
        for root in cls.run_roots():
            if not root.exists():
                continue
            # Live roots are flat; backup nests runs under v5/video, SwarmV1, etc.
            matches = root.rglob("frames-thread*") if root == BACKUP_ROOT else root.glob("frames-thread*")
            found.update(
                path.resolve()
                for path in matches
                if path.is_dir() and THREAD_FOLDER_NAME.match(path.name)
            )

        def sort_key(path: Path) -> tuple[int, str, int, str]:
            # Live notebooks/video first, then backup/<version>, then thread number.
            try:
                rel = path.relative_to(ROOT)
                parts = rel.parts
            except ValueError:
                parts = (path.name,)
            is_backup = 1 if parts and parts[0] == "backup" else 0
            version = parts[1] if is_backup and len(parts) > 1 else ""
            match = re.search(r"(\d+)$", path.name)
            thread_no = int(match.group(1)) if match else 0
            return (is_backup, version, thread_no, str(path))

        return sorted(found, key=sort_key)

    @classmethod
    def run_label(cls, path: Path) -> str:
        """Dropdown label distinguishing live vs backup/<version> runs."""
        path = Path(path).resolve()
        scenario = str(cls(path).run_info().get("scenario") or "").strip()
        try:
            parts = path.relative_to(ROOT).parts
        except ValueError:
            parts = (path.name,)

        if parts and parts[0] == "backup":
            version = parts[1] if len(parts) > 1 else "backup"
            label = f"{version} / {path.name}"
        elif parts[:2] == ("notebooks", "video"):
            label = f"live / {path.name}"
        else:
            # e.g. top-level video/frames-thread1 vs notebooks/video/frames-thread1
            parent = "/".join(parts[:-1]) if len(parts) > 1 else path.parent.name
            label = f"live ({parent}) / {path.name}"
        return f"{label} · {scenario}" if scenario else label

    @classmethod
    def latest(cls) -> BoardDataManager | None:
        """The most recently written run folder, or None before the first run."""
        runs = cls.list_runs()
        if not runs:
            return None
        return cls(frame_dir=max(runs, key=lambda path: path.stat().st_mtime))


    def _latest_frames(self, pattern: re.Pattern[str], glob: str) -> dict[int, tuple[int, Path]]:
        latest: dict[int, tuple[int, Path]] = {}
        for path in self.frame_dir.glob(glob):
            match = pattern.match(path.name)
            if match is None:
                continue
            agent_idx, step = int(match.group(1)), int(match.group(2))
            current = latest.get(agent_idx)
            if current is None or step > current[0]:
                latest[agent_idx] = (step, path)
        return latest

    def latest_agent_frames(self) -> dict[int, tuple[int, Path]]:
        """Each agent's latest observation frame."""
        return self._latest_frames(FRAME_NAME, "ui_agent_*_frame_*.png")


    def latest_shared_frame(self) -> tuple[int, Path] | None:
        """Newest whole-map frame, or None before the first tick."""
        latest: tuple[int, Path] | None = None
        for path in self.frame_dir.glob("shared_world_frame_*.png"):
            match = SHARED_FRAME_NAME.match(path.name)
            if match is None:
                continue
            step = int(match.group(1))
            if latest is None or step > latest[0]:
                latest = (step, path)
        return latest


    def _read_json(self, path: Path):
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None


    def agent_identities(self) -> dict[int, dict]:
        records = self._read_json(self._agents_path)
        if not isinstance(records, list):
            return {}
        return {int(record["idx"]): record for record in records if "idx" in record}


    def run_info(self) -> dict:
        record = self._read_json(self._run_path)
        return record if isinstance(record, dict) else {}


    def scorecard(self) -> dict | None:
        """The task's final scorecard, or None while the run is still going."""
        records = self._read_json(self._scorecard_path)
        if isinstance(records, list) and records and isinstance(records[0], dict):
            return records[0]
        return None


    @staticmethod
    def task_text(info: dict, messages: list[BoardMessage]) -> str:
        task = str(info.get("task") or "").strip()
        if task:
            return task
        for message in messages:
            if message.author == "system" and message.body.strip():
                return message.body.strip()
        return ""


    def load_messages(self) -> list[BoardMessage]:
        # read_messages returns newest first. The board shows the oldest at the top.
        if not self._blackboard_path.exists():
            return []
        return list(reversed(Blackboard(db_path=self._blackboard_path).read_messages()))
