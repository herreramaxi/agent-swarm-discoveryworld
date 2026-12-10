from pathlib import Path
from langchain.tools import BaseTool, tool

from a4ai_project.agents.agentic.common.skills.manager import SkillsManager


def make_load_skill_tool(skills_location: str | Path | None = None) -> BaseTool:
    @tool("load_skill")
    def _load_skill(skill_name: str) -> str:
        """Get the full markdown instructions of a skill given its name.
        The name must be copied verbatim from the Available Skills list.
        Args:
            skill_name: Exact skill name from the Available Skills list.
        """
        sm = SkillsManager(skills_location)
        return sm.GetSkillContent(skill_name)

    return _load_skill


def make_create_skill_tool(skills_location: str | Path | None = None) -> BaseTool:
    @tool("create_skill")
    def _create_skill(name: str, description: str, content: str) -> str:
        """Create a reusable skill, or replace the existing skill with the same name.
        Args:
            name: Short kebab-case skill name.
            description: One sentence stating the task or situation when an agent should load this skill.
            content: Compact step-by-step markdown procedure (<= 180 words, 5-6 concise numbered bullets; no UUIDs, coordinates, numbers, or seed-specific causal variables).
        """
        sm = SkillsManager(skills_location)
        skill_path_created = str(sm.create_skill(name, description, content))
        return f"Skill successfully created on path: {skill_path_created}"

    return _create_skill


load_skill = make_load_skill_tool()
create_skill = make_create_skill_tool()