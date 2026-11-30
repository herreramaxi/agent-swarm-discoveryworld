from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from a4ai_project.agents.agentic.AgentSwarm.communication.RouterSystem1 import RouterSystem1
from a4ai_project.agents.agentic.AgentSwarm.discovery_agent import SwarmAgentBase
from a4ai_project.agents.agentic.AgentSwarm.swarm_agent_member import STOP, SwarmAgentMember
from a4ai_project.agents.shared_model import FinishEpisode
from a4ai_project.agents.agentic.AgentSwarm.communication.blackboard import Blackboard

@dataclass
class Swarm:
    _blackboard: Blackboard = field(default_factory=lambda: Blackboard(router=RouterSystem1(), drop_tables=True))
    _swarm_members: list[SwarmAgentMember] = field(default_factory = list)
        
    def join(self, agents: SwarmAgentBase | list[SwarmAgentBase]):
        if not isinstance(agents, list):
            agents = [agents]
        for agent in agents:
            swarm_member = SwarmAgentMember(agent=agent)
            swarm_member.subscribe(self._blackboard)
            self._swarm_members.append(swarm_member)
            
    def invoke(self, task: str):    
        finished = None
        finished_by = None
        
        self._blackboard.broadcast_message("system", task)       
        
        with ThreadPoolExecutor(max_workers=len(self._swarm_members)) as pool:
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
                        # finished_by = futures[future].agent_nickname
                        for harness in self._swarm_members:
                            harness.queue.put(STOP)
            except BaseException:
                
                for harness in self._swarm_members:
                    harness.queue.put(STOP)
                raise
        
        if finished is None:
            raise RuntimeError("All harnesses exited without a FinishEpisode.")

        self._blackboard.backup()       
     
        response = {
            # "finished_by": finished_by,
            **finished.model_dump()
            }
        
        return response