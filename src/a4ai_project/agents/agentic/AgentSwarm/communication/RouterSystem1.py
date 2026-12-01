from dataclasses import dataclass, field
import os

from langsmith import get_current_run_tree, traceable
from typesafe_sdk import Noul, TypeSafeClient

@dataclass
class RouterSystem1:  
    criteria: dict[str,str] = field(default_factory=dict)
    client: TypeSafeClient | None = None
    threshold: float = 0.70
    
    def __post_init__(self):   
        if self.client is None:
            self.client = TypeSafeClient(
                api_key=os.environ["OPENROUTER_API_KEY"],
                base_url="https://openrouter.ai/api",
            )
        
        self.criteria.setdefault(
            "broadcast", "The author addresses everyone (@all or @broadcast), or has no specific addressee."
        )
           
    def register_destination(self, nickname: str, description: str):
        """Register a new agent with the router, providing a description of what messages are intended for it."""
        self.criteria[nickname] = description
        
    @traceable(name="System 1 router", run_type="llm", metadata={"ls_provider": "openrouter"})
    def infer_destination(self, message: str, *, author: str | None = None) -> list[str]:
        """Return each intended recipient, or ["broadcast"] for the whole board."""
        questions = {
            nickname: Noul(
                instructions=(
                    f"Is {nickname} an intended recipient of this message? "
                    "Several agents can be addressed. Distinguish an addressee from "
                    "the author or someone merely discussed in the message."
                ),
                criteria={"true": description},
            )
            for nickname, description in self.criteria.items()
            if nickname != "broadcast"
        }
        questions["broadcast"] = Noul(
            instructions="Does the author address the whole board, even if individual agents are also mentioned?",
            criteria={"true": self.criteria["broadcast"]},
        )
        result = self.client.system_one(
            state={"author": author, "message": message} if author is not None else message,
            model="jev-latest",
            questions=questions,
        )

        # Record the router's token usage so LangSmith can include it in the trace total.
        run = get_current_run_tree()
        if run is not None:
            usage = result.usage.model_dump(include={"input_tokens", "output_tokens"}, exclude_none=True)
            if "input_tokens" in usage and "output_tokens" in usage:
                usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
            run.set(metadata={"ls_model_name": result.model}, usage_metadata=usage)

        scores = {name: answer.noul for name, answer in result.nouls.items() if name in questions}
        destinations = [name for name, score in scores.items() if score >= self.threshold]
        if "broadcast" in destinations or not destinations:
            destinations = ["broadcast"]
        print(f"Message: {message}\nInferred destinations: {destinations} (probabilities: {scores})")
        return destinations
