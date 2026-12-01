from dataclasses import dataclass, field
from pathlib import Path
from threading import Thread

from a4ai_project.agents.agentic.AgentSwarm.environment.environment_manager import SharedEnvironment
from fastapi import FastAPI
from fastapi.responses import FileResponse
import uvicorn

from a4ai_project.ui.board_data_manager import BoardDataManager

@dataclass
class RunStatusAPI:
    env: SharedEnvironment
    board_data_manager: BoardDataManager
    host: str = "127.0.0.1"
    port: int = 8082
    _thread: Thread | None = field(default=None, init=False, repr=False)
    _server: uvicorn.Server | None = field(default=None, init=False, repr=False)

    def start(self):
        app = FastAPI()

        @app.get("/run")
        def run():
            info = dict(self.board_data_manager.run_info())
            info["currentStep"] = self.env.step_counter()
            info["threadFolder"] = str(Path(self.board_data_manager.frame_dir).resolve())
            return info

        @app.get("/agents")
        def agents():
            return list(self.board_data_manager.agent_identities().values())

        @app.get("/scorecards")
        def scorecards():
            card = self.env.task_scorecard()
            return card[0] if card else None

        @app.get("/messages")
        def messages():
            return [
                {
                    "id": m.id,
                    "author": m.author,
                    "body": m.body,
                    "created_at": m.created_at,
                }
                for m in self.board_data_manager.load_messages()
            ]

        @app.get("/frames")
        def frames():
            return {
                str(agent_idx): step
                for agent_idx, (step, _path) in self.board_data_manager.latest_agent_frames().items()
            }

        @app.get("/frames/{agent_idx}")
        def frame(agent_idx: int):
            frames = self.board_data_manager.latest_agent_frames()
            if agent_idx not in frames:
                return {"error": "no frame"}
            step, path = frames[agent_idx]
            return FileResponse(path, headers={"X-World-Step": str(step)})

        config = uvicorn.Config(app, host=self.host, port=self.port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = Thread(target=self._server.run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
