from collections.abc import Callable
from concurrent.futures import as_completed
from dataclasses import dataclass, field

from langsmith.utils import ContextThreadPoolExecutor

from a4ai_project.agents.agentic.AgentSwarm.discovery_agent import SwarmAgentBase
from a4ai_project.agents.agentic.AgentSwarm.swarm_agent_harness import SwarmAgentHarness, STOP
from a4ai_project.agents.shared_model import FinishEpisode
from a4ai_project.agents.agentic.AgentSwarm.communication.blackboard import Blackboard

@dataclass
class Swarm:
    storage: Blackboard
    _swarm_members: list[SwarmAgentHarness] = field(default_factory = list)
        
    def join(self, agents: SwarmAgentBase | list[SwarmAgentBase]):
        if not isinstance(agents, list):
            agents = [agents]
        for agent in agents:
            swarm_member = SwarmAgentHarness(agent=agent)
            swarm_member.subscribe(self.storage)
            self._swarm_members.append(swarm_member)
            
    def invoke(self, task: str, completion_message: Callable[[], str] | None = None):    
        finished = None
        finished_by = None
        
        self.storage.broadcast_message("system", task)
        if len(self.storage.list_clients()) <= 1:
            for harness in self._swarm_members:
                harness.inbox_timeout = 0

        #https://docs.langchain.com/langsmith/nest-traces#context-propagation-using-threading
        with ContextThreadPoolExecutor(max_workers=len(self._swarm_members)) as pool:
            try:
                futures = {
                    pool.submit(harness.invoke): harness
                    for harness in self._swarm_members
                }

                for future in as_completed(futures):
                    outcome = future.result()
                    if not isinstance(outcome, dict):
                        continue
                    structured = outcome.get("structured_response")
                    if finished is None and isinstance(structured, FinishEpisode):
                        finished = structured
                        # finished_by = futures[future].
                        
                        notice = completion_message() if completion_message else "Task completed."
                        self.storage.broadcast_message("system", notice) 
                        for harness in self._swarm_members:
                            harness.queue.put(STOP)
            except BaseException:
                
                for harness in self._swarm_members:
                    harness.queue.put(STOP)
                raise
        
        if finished is None:
            raise RuntimeError("All harnesses exited without a FinishEpisode.")

        # self.storage.backup()       
     
        response = {
            # "finished_by": finished_by,
            **finished.model_dump()
            }
        
        return response
