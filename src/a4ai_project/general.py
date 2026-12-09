import logging
from pathlib import Path
import shutil

from a4ai_project.agents.agentic.common.episodic.manager import EpisodicMemoryManager
from a4ai_project.agents.agentic.common.skills.manager import (
    DEFAULT_MEMORY_DIR,
    _find_project_root,
)


def get_tools_info(response, tool_name):
    tools_called = get_tool_Calls(response, tool_name)
    last_tool = tools_called[-1] if tools_called else None
    last_tool_status = last_tool.status if last_tool else "N/A"
    tool_calls = len(tools_called)

    return {
        "tool_calls": tool_calls,
        "last_tool_status": last_tool_status,
    }


def was_tool_called(response, tool_name):
    tools_called = get_tool_Calls(response, tool_name)
    return any(tools_called)


def get_tool_Calls(response, tool_name):
    return [
        m
        for m in response["messages"]
        if getattr(m, "type") == "tool" and m.name == tool_name
    ]


def clean_agentic_memory(memory_dir: str | Path | None = None) -> None:
    base = Path(memory_dir) if memory_dir is not None else DEFAULT_MEMORY_DIR
    skills_dir = base / "skills"
    episodic_dir = base / "episodic"

    logging.info(f"Cleaning agentic memory in {base}...")
    if skills_dir.exists():
        shutil.rmtree(skills_dir)
    skills_dir.mkdir(parents=True, exist_ok=True)
    EpisodicMemoryManager(episodic_dir).clear()


def initialize_logging(level):
    # https://docs.python.org/3/howto/logging.html
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(filename)s - %(funcName)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def backup_agentic_memory(
    dataset_version: str,
    model_name: str,
    memory_dir: str | Path | None = None,
) -> Path:
    base = Path(memory_dir) if memory_dir is not None else DEFAULT_MEMORY_DIR
    safe_model = model_name.replace("/", "-")
    backup_path = _find_project_root() / "backup" / dataset_version / safe_model

    logging.warning(f"Copying agentic memory into: {backup_path}")
    if backup_path.exists():
        shutil.rmtree(backup_path)

    backup_path.parent.mkdir(parents=True, exist_ok=True)
    if base.exists():
        shutil.copytree(base, backup_path)
    else:
        backup_path.mkdir(parents=True, exist_ok=True)
    return backup_path
