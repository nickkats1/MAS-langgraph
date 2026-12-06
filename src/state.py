import operator
from typing import Annotated, Literal, NotRequired, TypedDict

from pydantic import BaseModel, Field


class MAState(TypedDict):
    user_request: str
    audio_path: NotRequired[str]
    image_path: NotRequired[str]
    task: NotRequired[str]
    steps: NotRequired[int]
    results: Annotated[dict[str, str], operator.or_]
    final_report: NotRequired[str]


class Route(BaseModel):
    reasoning: str = Field(description="One sentence on why this is the next step.")
    next: Literal["audio_agent", "vision_agent", "research_agent", "writer"]
    task: str = Field(description="Instructions for the next agent, with the exact file path it needs and any earlier results that help. Empty when next is writer.")