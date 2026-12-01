from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random
import shutil

from discoveryworld.DiscoveryWorldAPI import DiscoveryWorldAPI
import pygame
from discoveryworld.Layer import Layer


def save_shared_frame(env: DiscoveryWorldAPI) -> Path:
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


@dataclass
class EnvironmentManager:
    threadId: int
    scenarioName: str
    difficultyStr: str
    seed: int = 0
    numUserAgents:int = 1
    spawnSeed: int|None = None
    _env: DiscoveryWorldAPI |None = None
    
    def build(self):
        self.clear_frame_dir()
        self._env = DiscoveryWorldAPI(threadID=self.threadId)
        success = self._env.loadScenario(
            scenarioName=self.scenarioName, 
            difficultyStr=self.difficultyStr, 
            randomSeed=self.seed, 
            numUserAgents=self.numUserAgents)
        
        if success == False:
            raise RuntimeError("Error: Could not load scenario '" + self.scenarioName + "' with difficulty '" + self.difficultyStr + "'.")
        if self._env.numUserAgents != self.numUserAgents:
            raise RuntimeError("Error: '" + self.scenarioName + "' (" + self.difficultyStr + ") spawned " + str(self._env.numUserAgents) + " user agents but " + str(self.numUserAgents) + " were requested.")
            return None
        if self.spawnSeed is not None:
            self.randomize_start_positions(self.spawnSeed)
            
        return self._env

    def frame_dir(self) -> Path:
        """Same relative path DiscoveryWorldAPI uses for this thread id."""
        return Path("video") / f"frames-thread{self.threadId}"

    def clear_frame_dir(self) -> None:
        """Remove a previous run that reused this thread id."""
        frame_dir = self.frame_dir()
        if frame_dir.exists():
            print(f"Clearing previous run folder: {frame_dir}")
            shutil.rmtree(frame_dir)
    
    def get_task_description(self):
        return self._env.world.taskScorer.tasks[0].taskDescription

    def task_score_message(self) -> str:
        """Plain-text scorecard for the blackboard at the moment the episode ends."""
        card = self._env.getTaskScorecard()[0]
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
    
    def randomize_start_positions(self,  spawn_seed: int) -> None:
        """Place each user agent on a distinct passable landmark."""
        world = self._env.world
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


    def save_shared_frame(self) -> Path:
        """Save the whole map with each user agent's index drawn on its tile."""
        return save_shared_frame(self._env)

