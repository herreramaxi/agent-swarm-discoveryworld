"""Reads the latest run folder and the blackboard. No widgets live here."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from pathlib import Path

from dotenv import load_dotenv

from a4ai_project.agents.agentic.AgentSwarm.communication.blackboard import Blackboard, BoardMessage

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env")

FRAMES_ROOT = ROOT / "notebooks" / "video"
FRAME_NAME = re.compile(r"ui_agent_(\d+)_frame_(\d+)\.png$")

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
        
        
    def save_task_info(self, scenarioName, difficultyStr,numUserAgents,task_description):
       self._run_path.write_text(
        json.dumps(
            {
                "scenario": scenarioName,
                "difficulty": difficultyStr,
                "agents": numUserAgents,
                "task": task_description,
            },
            ensure_ascii=False,
        ),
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
    def latest(cls) -> BoardDataManager | None:
        """The most recently written run folder, or None before the first run."""
        run_dirs = []
        for root in (FRAMES_ROOT, ROOT / "video"):
            if root.exists():
                run_dirs.extend(path for path in root.glob("frames-thread*") if path.is_dir())
        if not run_dirs:
            return None
        return cls(frame_dir=max(run_dirs, key=lambda path: path.stat().st_mtime))


    def latest_agent_frames(self) -> dict[int, tuple[int, Path]]:
        """Each agent's latest numbered viewport in this run."""
        latest: dict[int, tuple[int, Path]] = {}
        for path in self.frame_dir.glob("ui_agent_*_frame_*.png"):
            match = FRAME_NAME.match(path.name)
            if match is None:
                continue
            agent_idx, step = int(match.group(1)), int(match.group(2))
            current = latest.get(agent_idx)
            if current is None or step > current[0]:
                latest[agent_idx] = (step, path)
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
