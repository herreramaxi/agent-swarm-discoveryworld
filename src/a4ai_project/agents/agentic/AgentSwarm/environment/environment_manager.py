from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random
import shutil
import threading

from discoveryworld.DiscoveryWorldAPI import DiscoveryWorldAPI
import pygame
from discoveryworld.Layer import Layer


def clear_thread_folder(thread_id: int) -> None:
    """Remove a previous run that reused this thread id."""
    frame_dir = Path("video") / f"frames-thread{thread_id}"
    if not frame_dir.exists():
        return
    print(f"Clearing previous run folder: {frame_dir}")
    shutil.rmtree(frame_dir)


def _render_shared_frame(env: DiscoveryWorldAPI) -> Path:
    """Save the whole map with each user agent's index drawn on its tile."""
    world = env.world
    tile_size = 32
    surface = pygame.Surface((world.sizeX * tile_size, world.sizeY * tile_size))
    world.renderViewport(surface, 0, 0, world.sizeX, world.sizeY, 0, 0)

    ids_by_tile = defaultdict(list)
    for agent_idx, agent in enumerate(world.getUserAgents()):
        ids_by_tile[agent.getWorldLocation()].append(str(agent_idx))
    font = pygame.font.Font(None, 20)
    for (x, y), agent_ids in ids_by_tile.items():
        tile = pygame.Rect(x * tile_size, y * tile_size, tile_size, tile_size)
        pygame.draw.rect(surface, (255, 223, 94), tile, width=2)
        label = font.render("/".join(agent_ids), True, (255, 223, 94), (25, 25, 25))
        label_rect = label.get_rect(midbottom=tile.midtop if y else tile.midbottom)
        surface.blit(label, label_rect.clamp(surface.get_rect()))

    path = Path(env.FRAME_DIR) / f"shared_world_frame_{world.getStepCounter():04d}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surface, str(path))
    return path


class SharedEnvironment:
    """One DiscoveryWorld shared by several threads.

    Sprite sheets are pygame subsurfaces. A blit locks the sheet, so a second
    blit from another thread raises "Surfaces must not be locked during blit".
    """

    def __init__(self, api: DiscoveryWorldAPI):
        self._api = api
        self._lock = threading.Lock()

    def frame_dir(self) -> str:
        return self._api.FRAME_DIR

    def num_user_agents(self) -> int:
        return self._api.numUserAgents

    def agent_uuid(self, agent_idx: int) -> int:
        return self._api.ui[agent_idx].currentAgent.uuid

    def task_description(self) -> str:
        return self._api.world.taskScorer.tasks[0].taskDescription

    def list_known_actions(self):
        with self._lock:
            return self._api.listKnownActions(limited=False)

    def list_teleport_locations(self):
        with self._lock:
            return self._api.listTeleportLocationsDict()

    def get_observation(self, agent_idx: int):
        with self._lock:
            return self._api.getAgentObservation(agentIdx=agent_idx)

    def perform_action(self, agent_idx: int, action: dict):
        with self._lock:
            result = self._api.performAgentAction(agentIdx=agent_idx, actionJSON=action)
            if result.get("success") is False:
                result = {**result, "message": self._api.ui[agent_idx].lastActionMessage}
            return result

    def acted_agent_indices(self) -> set[int]:
        """Indices of user agents that have already spent their action in the current world step."""
        with self._lock:
            return set(self._api.agentsThatHaveActedThisStep)

    def has_acted_this_step(self, agent_idx: int) -> bool:
        with self._lock:
            return agent_idx in self._api.agentsThatHaveActedThisStep

    def tick(self, from_step: int | None = None):
        """Advance the world by one step.

        When `from_step` is provided, performs an atomic compare-and-tick so
        concurrent callers attempting to advance the same step only tick once.
        """
        with self._lock:
            current_step = self._api.world.getStepCounter()
            if from_step is not None and current_step != from_step:
                return {
                    "errors": [],
                    "success": True,
                    "already_advanced": True,
                    "world_step": current_step,
                }
            response = self._api.tick()
            new_step = self._api.world.getStepCounter()
            if from_step is not None:
                return {
                    **response,
                    "already_advanced": False,
                    "world_step": new_step,
                }
            return response

    def step_counter(self) -> int:
        with self._lock:
            return self._api.world.getStepCounter()

    def task_scorecard(self):
        with self._lock:
            return self._api.getTaskScorecard()

    def tasks_complete(self) -> bool:
        with self._lock:
            return self._api.areTasksComplete()

    def create_agent_video(self, agent_idx: int, filename: str) -> None:
        with self._lock:
            self._api.createAgentVideo(agentIdx=agent_idx, filenameOut=filename)

    def save_shared_frame(self) -> Path:
        """Save the whole map with each user agent's index drawn on its tile."""
        with self._lock:
            return _render_shared_frame(self._api)

    def randomize_spawns(self, spawn_seed: int) -> None:
        with self._lock:
            _place_agents_on_landmarks(self._api, spawn_seed)


@dataclass
class EnvironmentManager:
    threadId: int
    scenarioName: str
    difficultyStr: str
    seed: int = 0
    numUserAgents:int = 1
    spawnSeed: int|None = None
    _env: SharedEnvironment | None = None
    
    def build(self) -> SharedEnvironment:
        self.clear_frame_dir()
        api = DiscoveryWorldAPI(threadID=self.threadId)
        success = api.loadScenario(
            scenarioName=self.scenarioName, 
            difficultyStr=self.difficultyStr, 
            randomSeed=self.seed, 
            numUserAgents=self.numUserAgents)
        
        if success == False:
            raise RuntimeError("Error: Could not load scenario '" + self.scenarioName + "' with difficulty '" + self.difficultyStr + "'.")
        if api.numUserAgents != self.numUserAgents:
            raise RuntimeError("Error: '" + self.scenarioName + "' (" + self.difficultyStr + ") spawned " + str(api.numUserAgents) + " user agents but " + str(self.numUserAgents) + " were requested.")
        if self.spawnSeed is not None:
            _place_agents_on_landmarks(api, self.spawnSeed)

        self._env = SharedEnvironment(api)
        return self._env

    def frame_dir(self) -> Path:
        """Same relative path DiscoveryWorldAPI uses for this thread id."""
        return Path("video") / f"frames-thread{self.threadId}"

    def clear_frame_dir(self) -> None:
        """Remove a previous run that reused this thread id."""
        clear_thread_folder(self.threadId)
    
    def get_task_description(self):
        return self._env.task_description()

    def task_score_message(self) -> str:
        """Plain-text scorecard for the blackboard at the moment the episode ends."""
        card = self._env.task_scorecard()[0]
        normalized = card.get("scoreNormalized")
        normalized_text = f"{normalized:.2f}" if isinstance(normalized, (int, float)) else str(normalized)
        if card.get("completedSuccessfully"):
            headline = "Task completed successfully."
        elif card.get("completed"):
            headline = "Task completed."
        else:
            headline = "Episode finished. The task is not complete."
        lines = [
            headline,
            f"task: {card.get('taskName')}",
            f"score: {card.get('score')}/{card.get('maxScore')} (normalized {normalized_text})",
            f"completed: {bool(card.get('completed'))}",
            f"completedSuccessfully: {bool(card.get('completedSuccessfully'))}",
        ]
        items = card.get("scoreCard") or []
        if items:
            lines.append("items:")
            for item in items:
                state = "done" if item.get("completed") else "open"
                lines.append(f"- {item.get('name')}: {item.get('score')}/{item.get('maxScore')} ({state})")
        return "\n".join(lines) 
    
    def randomize_start_positions(self, spawn_seed: int) -> None:
        """Place each user agent on a distinct passable landmark."""
        if self._env is None:
            raise RuntimeError("Environment is not built.")
        self._env.randomize_spawns(spawn_seed)

    def save_shared_frame(self) -> Path:
        """Save the whole map with each user agent's index drawn on its tile."""
        if self._env is None:
            raise RuntimeError("Environment is not built.")
        return self._env.save_shared_frame()


def _place_agents_on_landmarks(api: DiscoveryWorldAPI, spawn_seed: int) -> None:
    world = api.world
    agents = world.getUserAgents()
    occupied = {agent.getWorldLocation() for agent in agents + world.getNPCAgents()}
    landmarks = {}
    for name, location in sorted(world.getTeleportLocations().items()):
        position = (location["gridX"], location["gridY"])
        if position not in occupied and world.isPassable(*position)[0]:
            landmarks.setdefault(position, name)
    if len(landmarks) < len(agents):
        raise ValueError(f"Need {len(agents)} unoccupied landmarks, found {len(landmarks)}.")

    positions = Random(spawn_seed).sample(list(landmarks), len(agents))
    for agent_idx, (agent, (x, y)) in enumerate(zip(agents, positions)):
        world.removeObject(agent)
        world.addObject(x, y, Layer.AGENT, agent)
        print(f"Agent {agent_idx} spawn: {landmarks[(x, y)]} at ({x}, {y})")

