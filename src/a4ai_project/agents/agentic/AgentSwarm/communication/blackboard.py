from contextlib import contextmanager
from queue import Queue
from typing import Any, Iterator
from a4ai_project.agents.agentic.AgentSwarm.communication.RouterSystem1 import RouterSystem1
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import sqlite3


# def default_blackboard_path() -> Path:
#     return Path("blackboard.sqlite")

@dataclass
class BoardMessage:
    id:int
    author: str
    body: str
    created_at: str
    
    def get_formatted_messsage(self):
        return f"{self.author}: {self.body}"

@dataclass
class Blackboard:
    router: RouterSystem1 = field(default_factory=RouterSystem1)
    inboxes_by_topic: dict[str, Queue] = field(default_factory=dict)
    clients_by_nickname: dict[str, dict[str, Any]] = field(default_factory=dict)
    db_path: Path = Path("blackboard.sqlite")
    drop_tables: bool = False
    # field(default_factory=default_blackboard_path)
        
    def __post_init__(self):
        self.db_path = Path(self.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            
            if self.drop_tables:
                print(f"drop_tables is enabled -> dropping tables...")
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
        db_path  = db_path if  db_path  else  self.db_path        
        connection = sqlite3.connect(db_path, autocommit=True)
        try:
            connection.execute("PRAGMA busy_timeout=5000")
            yield connection
        finally:
            connection.close()
    
    def subscribe(self, agent: Any) -> Queue: 
        queue =  Queue()    
        self.inboxes_by_topic[agent.agent_nickname] =  queue
        self.clients_by_nickname[agent.agent_nickname] = {
            "nickname": agent.agent_nickname,
            "agent_idx": agent.agent_idx,
            "uuid": agent.uuid,
        }
        
        self.router.register_destination(agent.agent_nickname, f"Messages addressed to {agent.agent_nickname}, agent index {agent.agent_idx}, UUID {agent.uuid}")      
      
        return queue

    def list_clients(self) -> list[dict[str, Any]]:
        """Agents that have subscribed and can receive messages."""
        return list(self.clients_by_nickname.values())
                           
    def _publish_message(self, author: str, message: str, destinations: list[str]) -> BoardMessage:
        recipients = list(dict.fromkeys(destinations))
        if recipients == ["broadcast"]:
            inboxes = [inbox for name, inbox in self.inboxes_by_topic.items() if name != author]
        else:
            if not recipients:
                raise ValueError("A blackboard message needs a destination.")
            inboxes = []
            for name in recipients:
                if name not in self.inboxes_by_topic:
                    raise ValueError(f"Wrong destination inbox: {name}")
                inboxes.append(self.inboxes_by_topic[name])

        created_at_iso = datetime.now(timezone.utc).isoformat()
        
        with self._connection() as db:
            cursor = db.execute(
                "INSERT INTO messages(author, body, created_at) VALUES (?,?,?)",
                (author, message, created_at_iso)
            )
            message_id = cursor.lastrowid

        board_message = BoardMessage(message_id, author, message, created_at=created_at_iso)
        for inbox in inboxes:
            inbox.put(board_message)
        return board_message
    
    def post_message(self, author: str, message: str) -> BoardMessage:
        destinations = self.router.infer_destination(message, author=author)
        return self._publish_message(author, message, destinations)
        
    def broadcast_message(self, author: str, message: str) -> BoardMessage:
        return self._publish_message(author, message, ["broadcast"])
    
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
            messages = []
            
            for id, author, body, created_at in rows:
                messages.append(BoardMessage(id, author, body, created_at))    
                
            return messages
    
    # async def wait(self, agent: Any, timeout_seconds: float) -> bool:
    #     try:
    #         await asyncio.wait_for(
    #             self.inboxes[agent.agent_idx].wait(),
    #             timeout=timeout_seconds
    #         )
    #         
    #         return True
    #     except TimeoutError:
    #         return False
