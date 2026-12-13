from pathlib import Path
from typing import Any
import uuid

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from a4ai_project.agents.agentic.common.skills.manager import DEFAULT_MEMORY_DIR

load_dotenv(override=True)

DEFAULT_EPISODIC_DIR: Path = DEFAULT_MEMORY_DIR / "episodic"


class EpisodeReflection(BaseModel):
    context_tags: str = Field(
        description="2-4 comma-separated general mechanic or domain tags (e.g. 'instrument_calibration, dialogue_tuning, step_budget, role_handoff')."
    )
    episode_summary: str = Field(
        description="One short sentence stating the outcome and main bottleneck or turning point."
    )
    what_worked: str = Field(
        description="1 concise sentence on a specific coordination, pacing, or verification tactic that saved steps (do not repeat generic task instructions)."
    )
    what_to_avoid: str = Field(
        description="1-2 concise sentences on concrete failure traps, action-precondition errors, or premature assumptions hit in this run."
    )


class EpisodicMemoryManager:
    def __init__(
        self,
        location: str | Path | None = None,
        embedding_function: Any | None = None,
    ) -> None:
        self.location = Path(location) if location is not None else DEFAULT_EPISODIC_DIR
        self.location.mkdir(parents=True, exist_ok=True)
        self._ef = embedding_function or OpenAIEmbeddingFunction(
            model_name="text-embedding-3-small",
            api_key_env_var="OPENAI_API_KEY",
        )
        self._client = chromadb.PersistentClient(path=str(self.location))
        self._collection = self._open_collection()

    def _open_collection(self):
        #https://docs.trychroma.com/docs/collections/configure#what-is-an-hnsw-index
        return self._client.get_or_create_collection(
            name="episodic_memory",
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, task_description: str, reflection: EpisodeReflection) -> str:
        doc_id = str(uuid.uuid4())
        doc = f"{task_description}\n{reflection.context_tags}\n{reflection.episode_summary}"
        self._collection.add(
            ids=[doc_id],
            documents=[doc],
            metadatas=[reflection.model_dump()],
        )
        return doc_id

    def recall_prompt(
        self, query: str, k: int = 2, max_distance: float = 0.55
    ) -> str:
        if not query or not query.strip():
            return ""
        count = self._collection.count()
        if count == 0:
            return ""
        res = self._collection.query(
            query_texts=[query],
            n_results=min(k, count),
            include=["metadatas", "distances"],
        )
        hits = [
            m
            for m, d in zip(res["metadatas"][0], res["distances"][0])
            if d <= max_distance
        ]
        if not hits:
            return ""

        lines = ["## Episodic Memory (Pitfalls & Pacing Lessons from Past Runs)"]
        for i, m in enumerate(hits, 1):
            lines.append(
                f"{i}. **Summary:** {m['episode_summary']}\n"
                f"   - **What worked:** {m['what_worked']}\n"
                f"   - **What to avoid:** {m['what_to_avoid']}"
            )
        return "\n".join(lines)

    def load_episodes(self) -> list[dict[str, Any]]:
        res = self._collection.get(include=["metadatas", "documents"])
        return [
            {"id": i, "document": d, "metadata": m}
            for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])
        ]

    def clear(self) -> None:
        self._client.delete_collection("episodic_memory")
        self._collection = self._open_collection()
