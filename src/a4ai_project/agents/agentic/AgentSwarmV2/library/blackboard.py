from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue
import sqlite3
import threading
import time
from typing import Any, Iterator, Literal

from a4ai_project.agents.agentic.AgentSwarm.communication.RouterSystem1 import RouterSystem1

STOP = object()
AgentStatus = Literal["active", "standby"]


@dataclass
class BoardMessage:
    id: int
    author: str
    body: str
    created_at: str

    def get_formatted_messsage(self) -> str:
        return f"{self.author}: {self.body}"

    def get_formatted_message(self) -> str:
        return f"{self.author}: {self.body}"


@dataclass(frozen=True)
class Signal:
    """Lightweight ephemeral event delivered in-memory without SQLite or LLM routing."""

    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    sender: str = "system"
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass
class WaitOutcome:
    """Coalesced result of waiting on an agent's blackboard mailbox."""

    messages: list[BoardMessage] = field(default_factory=list)
    signals: list[Signal] = field(default_factory=list)
    stopped: bool = False
    timed_out: bool = False
    satisfied_predicate: bool = False


@dataclass
class Blackboard:
    router: RouterSystem1 = field(default_factory=RouterSystem1)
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

    def __post_init__(self):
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
        queue = Queue()
        with self._state_lock:
            self.inboxes_by_topic[agent.agent_nickname] = queue
            self.clients_by_nickname[agent.agent_nickname] = {
                "nickname": agent.agent_nickname,
                "agent_idx": agent.agent_idx,
                "uuid": agent.uuid,
                "status": "active",
            }

        self.router.register_destination(
            agent.agent_nickname,
            f"Messages addressed to {agent.agent_nickname}, agent index {agent.agent_idx}, UUID {agent.uuid}",
        )
        return queue

    def list_clients(self) -> list[dict[str, Any]]:
        """Agents that have subscribed and can receive messages."""
        with self._state_lock:
            return [dict(info) for info in self.clients_by_nickname.values()]

    def set_agent_status(self, nickname: str, status: AgentStatus) -> tuple[bool, str]:
        """Update an agent's coordination status ('active' or 'standby').

        Prevents total swarm deadlock by refusing 'standby' if no active peer remains.
        """
        with self._state_lock:
            if nickname not in self.clients_by_nickname:
                return False, f"Unknown agent '{nickname}'."

            if status == "standby":
                peers = [
                    info
                    for name, info in self.clients_by_nickname.items()
                    if name != nickname
                ]
                if not peers:
                    return False, "Cannot enter standby: no peers are online."
                if all(peer.get("status") == "standby" for peer in peers):
                    return (
                        False,
                        "Cannot enter standby: all peers are already on standby. Stay active.",
                    )

            self.clients_by_nickname[nickname]["status"] = status
            return True, status

    def get_agent_status(self, nickname: str) -> AgentStatus:
        with self._state_lock:
            info = self.clients_by_nickname.get(nickname)
            if not info:
                return "active"
            return info.get("status", "active")

    def stop(self) -> None:
        """Signal all subscribed agents to stop and unblock any waiting queues."""
        self._stop_event.set()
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
        inboxes: list[Queue] = []
        if deliver_to_inboxes:
            with self._state_lock:
                if recipients == ["broadcast"]:
                    inboxes = [
                        inbox
                        for name, inbox in self.inboxes_by_topic.items()
                        if name != author
                    ]
                else:
                    if not recipients:
                        raise ValueError("A blackboard message needs a destination.")
                    for name in recipients:
                        if name not in self.inboxes_by_topic:
                            raise ValueError(f"Wrong destination inbox: {name}")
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

    def publish_signal(
        self,
        kind: str,
        payload: dict[str, Any] | None = None,
        *,
        sender: str = "system",
        exclude: str | None = None,
    ) -> Signal:
        """Broadcast an ephemeral signal to subscriber mailboxes (no SQLite / router)."""
        signal = Signal(kind=kind, payload=dict(payload or {}), sender=sender)
        with self._state_lock:
            inboxes = [
                inbox
                for name, inbox in self.inboxes_by_topic.items()
                if name != exclude
            ]
        for inbox in inboxes:
            inbox.put(signal)
        return signal

    def has_pending_mail(self, nickname: str) -> bool:
        """True if at least one unread BoardMessage is queued for `nickname`."""
        with self._state_lock:
            inbox = self.inboxes_by_topic.get(nickname)
        if inbox is None:
            return False
        with inbox.mutex:
            return any(isinstance(item, BoardMessage) for item in inbox.queue)

    def drain_messages(self, nickname: str) -> list[BoardMessage]:
        """Non-blocking drain of pending BoardMessages for an already-awake agent."""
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

    def wait_for_events(
        self,
        nickname: str,
        *,
        messages_only: bool = False,
        stop_if: Callable[[], bool] | None = None,
        timeout: float = 60.0,
    ) -> WaitOutcome:
        """Block until mailbox activity, `stop_if()` becomes True, STOP, or timeout."""
        if self.is_stopped():
            return WaitOutcome(stopped=True)

        with self._state_lock:
            inbox = self.inboxes_by_topic.get(nickname)
        if inbox is None:
            return WaitOutcome(timed_out=True)

        messages: list[BoardMessage] = []
        signals: list[Signal] = []

        if self._drain_into(inbox, messages, signals, messages_only=messages_only):
            return WaitOutcome(messages=messages, signals=signals, stopped=True)
        if messages or signals:
            return WaitOutcome(messages=messages, signals=signals)

        if stop_if is not None and stop_if():
            return WaitOutcome(satisfied_predicate=True)

        deadline = time.monotonic() + max(float(timeout), 0.0)
        while True:
            if self.is_stopped():
                return WaitOutcome(messages=messages, signals=signals, stopped=True)
            if stop_if is not None and stop_if():
                return WaitOutcome(
                    messages=messages, signals=signals, satisfied_predicate=True
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return WaitOutcome(messages=messages, signals=signals, timed_out=True)

            try:
                item = inbox.get(timeout=remaining)
            except Empty:
                return WaitOutcome(messages=messages, signals=signals, timed_out=True)

            inbox.task_done()
            if item is STOP or self.is_stopped():
                self._stop_event.set()
                return WaitOutcome(messages=messages, signals=signals, stopped=True)
            if isinstance(item, Signal):
                if messages_only:
                    continue
                signals.append(item)
            elif isinstance(item, BoardMessage):
                messages.append(item)

            stopped = self._drain_into(
                inbox, messages, signals, messages_only=messages_only
            )
            return WaitOutcome(messages=messages, signals=signals, stopped=stopped)

    def _drain_into(
        self,
        inbox: Queue,
        messages: list[BoardMessage],
        signals: list[Signal],
        *,
        messages_only: bool,
    ) -> bool:
        """Drain remaining items non-blocking. Returns True if STOP was seen."""
        while True:
            try:
                item = inbox.get_nowait()
            except Empty:
                return False
            inbox.task_done()
            if item is STOP:
                self._stop_event.set()
                return True
            if isinstance(item, BoardMessage):
                messages.append(item)
            elif isinstance(item, Signal) and not messages_only:
                signals.append(item)

    def read_messages(self, limit: int | None = None) -> list[BoardMessage]:
        with self._connection() as db:
            if limit is None:
                cursor = db.execute("SELECT * FROM messages ORDER BY id DESC")
            else:
                cursor = db.execute(
                    "SELECT * FROM messages ORDER BY id DESC LIMIT ?",
                    (limit,),
                )

            rows = cursor.fetchall()
            return [
                BoardMessage(id, author, body, created_at)
                for id, author, body, created_at in rows
            ]
