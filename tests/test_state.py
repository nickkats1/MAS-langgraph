import pytest
from pydantic import ValidationError

from src.state import MAState, Route


def test_state_fields():
    assert set(MAState.__annotations__) == {
        "user_request", "audio_path", "image_path", "task", "steps", "results", "final_report",
    }


@pytest.mark.parametrize("choice", ["audio_agent", "vision_agent", "research_agent", "writer"])
def test_route_accepts_every_graph_node(choice):
    assert Route(next=choice, reasoning="why", task="t").next == choice


def test_route_rejects_unknown_agent():
    with pytest.raises(ValidationError):
        Route(next="supervisor", reasoning="why", task="t")


def test_route_requires_a_task():
    with pytest.raises(ValidationError):
        Route(next="writer", reasoning="why")