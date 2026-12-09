from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue
import sqlite3
import threading
from typing import Any, Iterator, Literal

from a4ai_project.agents.agentic.AgentSwarm.communication.RouterSystem1 import (
    RouterSystem1,
)
from a4ai_project.agents.agentic.AgentSwarmV3.library.phase_barrier import PhaseBarrier

STOP = object()
AgentStatus = Literal["active", "waiting"]


@dataclass
class BoardMessage:
    id: int
    author: str
    body: str
    created_at: str

    def get_formatted_message(self) -> str:
        return f"{self.author}: {self.body}"

    def get_formatted_message(self) -> str:
        return f"{self.author}: {self.body}"


@dataclass
class WaitOutcome:
    """Result of waiting for a Blackboard message (zero timeouts)."""

    messages: list[BoardMessage] = field(default_factory=list)
    stopped: bool = False
    refused: bool = False
    refusal_reason: str = ""


@dataclass
class Blackboard:
    router: RouterSystem1 = field(default_factory=RouterSystem1)
    turn_barrier: PhaseBarrier | None = None
    inboxes_by_topic: dict[str, Queue] = field(default_factory=dict)
    clients_by_nickname: dict[str, dict[str, Any]] = field(default_factory=dict)
    db_path: Path = Path("blackboard.sqlite")
    drop_tables: bool = False
    _state_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    _stop_event: threading.Event = field(
        default_factory=threading.Event, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.db_path = Path(self.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.execute("PRAGMA journal_mode=WAL")

            if self.drop_tables:
                print("drop_tables is enabled -> dropping tables...")
                db.execute("DROP TABLE IF EXISTS messages")

            db.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    author TEXT NOT NULL,
                    body TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def backup(self) -> str:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path_db_backup = self.db_path.with_name(f"blackboard-{stamp}.sqlite")
        path_db_backup.parent.mkdir(parents=True, exist_ok=True)

        print(f"backing-up database into: {path_db_backup}")
        with self._connection() as source, sqlite3.connect(path_db_backup) as destination:
            source.backup(destination)

        return str(path_db_backup)

    @contextmanager
    def _connection(self, db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
        """Open a connection on the calling thread and close it before returning."""
        db_path = db_path if db_path else self.db_path
        connection = sqlite3.connect(db_path, autocommit=True)
        try:
            connection.execute("PRAGMA busy_timeout=5000")
            yield connection
        finally:
            connection.close()

    def subscribe(self, agent: Any) -> Queue:
        queue: Queue = Queue()
        with self._state_lock:
            self.inboxes_by_topic[agent.agent_nickname] = queue
            self.clients_by_nickname[agent.agent_nickname] = {
                "nickname": agent.agent_nickname,
                "agent_idx": agent.agent_idx,
                "uuid": agent.uuid,
                "status": "active",
            }
        if self.turn_barrier is not None:
            self.turn_barrier.register(agent.agent_nickname)

        self.router.register_destination(
            agent.agent_nickname,
            f"Messages addressed to {agent.agent_nickname}, agent index {agent.agent_idx}, UUID {agent.uuid}",
        )
        return queue

    def unsubscribe(self, nickname: str) -> None:
        """Permanently release an exiting agent from any attached turn barrier."""
        if self.turn_barrier is not None:
            self.turn_barrier.deregister(nickname, allow_empty=True)

    def list_clients(self) -> list[dict[str, Any]]:
        """Agents that have subscribed and their current status."""
        with self._state_lock:
            return [dict(info) for info in self.clients_by_nickname.values()]

    def stop(self) -> None:
        """Signal all subscribed agents to stop and unblock barriers and queues."""
        self._stop_event.set()
        if self.turn_barrier is not None:
            self.turn_barrier.stop()
        with self._state_lock:
            inboxes = list(self.inboxes_by_topic.values())
        for inbox in inboxes:
            inbox.put(STOP)

    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    def _publish_message(
        self,
        author: str,
        message: str,
        destinations: list[str],
        *,
        deliver_to_inboxes: bool = True,
    ) -> BoardMessage:
        recipients = list(dict.fromkeys(destinations))
        recipient_names: list[str] = []
        inboxes: list[Queue] = []

        if deliver_to_inboxes:
            with self._state_lock:
                if recipients == ["broadcast"]:
                    for name, inbox in self.inboxes_by_topic.items():
                        if name != author:
                            recipient_names.append(name)
                            inboxes.append(inbox)
                else:
                    if not recipients:
                        raise ValueError("A blackboard message needs a destination.")
                    for name in recipients:
                        if name not in self.inboxes_by_topic:
                            raise ValueError(f"Wrong destination inbox: {name}")
                        recipient_names.append(name)
                        inboxes.append(self.inboxes_by_topic[name])

        created_at_iso = datetime.now(timezone.utc).isoformat()
        with self._connection() as db:
            cursor = db.execute(
                "INSERT INTO messages(author, body, created_at) VALUES (?,?,?)",
                (author, message, created_at_iso),
            )
            message_id = cursor.lastrowid

        board_message = BoardMessage(
            message_id, author, message, created_at=created_at_iso
        )

        if recipient_names:
            # Re-register recipients before enqueuing so an immediate handoff
            # (`post_message` -> `wait_for_message`) sees the woken peer as active.
            if self.turn_barrier is not None:
                for name in recipient_names:
                    self.turn_barrier.register(name)
            with self._state_lock:
                for name in recipient_names:
                    if name in self.clients_by_nickname:
                        self.clients_by_nickname[name]["status"] = "active"
            for inbox in inboxes:
                inbox.put(board_message)

        return board_message

    def post_message(self, author: str, message: str) -> BoardMessage:
        destinations = self.router.infer_destination(message, author=author)
        return self._publish_message(author, message, destinations)

    def broadcast_message(
        self, author: str, message: str, *, deliver_to_inboxes: bool = True
    ) -> BoardMessage:
        return self._publish_message(
            author, message, ["broadcast"], deliver_to_inboxes=deliver_to_inboxes
        )

    def drain_messages(self, nickname: str) -> list[BoardMessage]:
        """Non-blocking drain of pending BoardMessages for an active agent."""
        with self._state_lock:
            inbox = self.inboxes_by_topic.get(nickname)
        if inbox is None:
            return []

        messages: list[BoardMessage] = []
        while True:
            try:
                item = inbox.get_nowait()
            except Empty:
                break
            inbox.task_done()
            if item is STOP:
                self._stop_event.set()
                inbox.put(STOP)
                break
            if isinstance(item, BoardMessage):
                messages.append(item)
        return messages

    def wait_for_message(self, nickname: str) -> WaitOutcome:
        """Block until a Blackboard message arrives or the episode stops (no timeout).

        Temporarily deregisters `nickname` from `turn_barrier` while waiting so
        active peers can keep advancing phases on their own. Refuses if no active
        peer would remain to send a wake message.
        """
        if self.is_stopped():
            return WaitOutcome(stopped=True)

        with self._state_lock:
            inbox = self.inboxes_by_topic.get(nickname)
        if inbox is None:
            return WaitOutcome(
                refused=True, refusal_reason=f"Unknown agent '{nickname}'."
            )

        immediate = self.drain_messages(nickname)
        if self.is_stopped():
            return WaitOutcome(messages=immediate, stopped=True)
        if immediate:
            return WaitOutcome(messages=immediate)

        ok, reason = self._enter_waiting(nickname)
        if not ok:
            # Check once more in case a peer sent us mail right before parking.
            late_mail = self.drain_messages(nickname)
            if late_mail:
                return WaitOutcome(messages=late_mail)
            return WaitOutcome(refused=True, refusal_reason=reason)

        try:
            # Re-drain after deregistering to close the window between the initial
            # drain and `turn_barrier.deregister`.
            after_deregister = self.drain_messages(nickname)
            if self.is_stopped():
                return WaitOutcome(messages=after_deregister, stopped=True)
            if after_deregister:
                return WaitOutcome(messages=after_deregister)

            messages: list[BoardMessage] = []
            while True:
                if self.is_stopped():
                    return WaitOutcome(messages=messages, stopped=True)
                item = inbox.get()
                inbox.task_done()
                if item is STOP or self.is_stopped():
                    self._stop_event.set()
                    return WaitOutcome(messages=messages, stopped=True)
                if isinstance(item, BoardMessage):
                    messages.append(item)
                    messages.extend(self.drain_messages(nickname))
                    return WaitOutcome(
                        messages=messages, stopped=self.is_stopped()
                    )
        finally:
            self._exit_waiting(nickname)

    def _enter_waiting(self, nickname: str) -> tuple[bool, str]:
        if self.turn_barrier is not None:
            ok, reason = self.turn_barrier.deregister(nickname, allow_empty=False)
            if not ok:
                return False, reason
            with self._state_lock:
                if nickname in self.clients_by_nickname:
                    self.clients_by_nickname[nickname]["status"] = "waiting"
            return True, "waiting"

        with self._state_lock:
            if nickname not in self.clients_by_nickname:
                return False, f"Unknown agent '{nickname}'."
            peers = [
                info
                for name, info in self.clients_by_nickname.items()
                if name != nickname
            ]
            if not peers or all(peer.get("status") == "waiting" for peer in peers):
                return (
                    False,
                    "Cannot wait for a message: no active teammates remain to wake you.",
                )
            self.clients_by_nickname[nickname]["status"] = "waiting"
            return True, "waiting"

    def _exit_waiting(self, nickname: str) -> None:
        if self.turn_barrier is not None and not self.is_stopped():
            self.turn_barrier.register(nickname)
        with self._state_lock:
            if nickname in self.clients_by_nickname:
                self.clients_by_nickname[nickname]["status"] = "active"

    def read_messages(self, limit: int | None = None, descending: bool = True) -> list[BoardMessage]:
        query = "SELECT * FROM messages ORDER BY id DESC" if descending else "SELECT * FROM messages ORDER BY id ASC"    
        with self._connection() as db:
            if limit is None:
                cursor = db.execute(query)
            else:
                cursor = db.execute(
                    query + " LIMIT ?",
                    (limit,),
                )
            rows = cursor.fetchall()
            return [
                BoardMessage(id, author, body, created_at)
                for id, author, body, created_at in rows
            ]
