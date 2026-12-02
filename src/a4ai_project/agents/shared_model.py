from typing import Literal
from pydantic import BaseModel, Field

class WorldAction(BaseModel):
    """An action and its arguments for the DiscoveryWorld agent (Use this when agent is not in dialogue)."""
    action: str = Field(description="Name of the action to perform, or null if ")
    arg1: int | str | None = Field(description="First argument, or null if unused")
    arg2: int | str | None = Field(description="Second argument, or null if unused")
    # chosen_dialog_option_int: int = Field(description="Number of the dialog option to select")
    
class DialogueChoice(BaseModel):
    """An option selected from the current dialog (Use this when agent is in dialogue)."""
    chosen_dialog_option_int: int = Field(description="Number of the dialog option to select")

class PassStep(BaseModel):
    """Pass this world step without performing an action (advances one simulation tick)."""
    pass_step: Literal[True] = Field(
        description="Set to true to pass this world step without acting."
    )
    
class ContinueEpisode(BaseModel):
    """End this turn and wait to be woken again."""

    turn_summary: str = Field(
        description="Briefly state what you did, observed, or learned this turn."
    )
    waiting_for: str | None = Field(
        default=None,
        description="A reply or event you expect, if any.",
    )
    wait_seconds: int = Field(
        default=5,
        description=(
            "Seconds you are willing to wait for another agent before continuing. "
            "Use 0 to continue immediately. "
            "Use a higher value, at most 15, only when you are blocked on a peer."
        ),
    )

class FinishEpisode(BaseModel):
    """End the episode for every agent."""

    reason: Literal["solved", "cannot_complete"]
    final_summary: str = Field(
        description="Give the findings and evidence that justify ending the episode."
    )