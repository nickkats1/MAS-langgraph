from datetime import date

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from conftest import FakeAgent
from src.nodes import specialist
from src.prompts import RESEARCH_AGENT_PROMPT

NODES = [
    (specialist.audio_node, "audio_agent", "transcribe-audio"),
    (specialist.vision_node, "vision_agent", "vision-qa"),
    (specialist.research_node, "research_agent", "search"),
]
STATE = {"user_request": "q", "task": "Describe /tmp/dog.jpg"}


class FakeDate:
    @staticmethod
    def today():
        return date(2026, 12, 5)


@pytest.mark.parametrize("node, name, tool", NODES)
def test_agent_uses_its_tool_and_stores_its_result(agents, node, name, tool):
    assert node(STATE) == {"results": {name: "answer"}}
    assert [t.name for t in agents[0]["tools"]] == [tool]


def test_agent_receives_supervisor_task(agents):
    specialist.vision_node(STATE)
    (message,) = agents[0]["agent"].inputs["messages"]
    assert isinstance(message, HumanMessage)
    assert message.content == STATE["task"]


@pytest.mark.parametrize("node, must_call_tool", [
    (specialist.audio_node, True),
    (specialist.vision_node, True),
    (specialist.research_node, False),
])
def test_tool_rule_only_for_audio_and_vision(agents, node, must_call_tool):
    node(STATE)
    assert agents[0]["system_prompt"].endswith(specialist.TOOL_RULE) == must_call_tool


def test_research_prompt_gets_todays_date(agents, monkeypatch):
    monkeypatch.setattr(specialist, "date", FakeDate)
    specialist.research_node(STATE)
    assert agents[0]["system_prompt"] == RESEARCH_AGENT_PROMPT.replace("{today}", "December 05, 2026")


@pytest.mark.parametrize("node, name, tool", NODES)
def test_answer_without_tool_call_is_replaced(monkeypatch, node, name, tool):
    monkeypatch.setattr(specialist, "get_subagent_llm", lambda: "model")
    monkeypatch.setattr(specialist, "create_agent", lambda **kwargs: FakeAgent([AIMessage(content="a guess")]))
    assert node(STATE) == {"results": {name: specialist.NO_TOOL_RESULT}}

def test_tool_trace_records_actual_invocation_and_completion(capsys):
    from langchain_core.tools import tool

    @tool("example-tool")
    def example_tool(question: str) -> str:
        """Return the supplied question."""
        return question

    result = example_tool.invoke(
        {"question": "What animal?"},
        config={"callbacks": [specialist.ToolTrace("vision_agent")]},
    )
    assert result == "What animal?"
    output = capsys.readouterr().out
    assert "[vision_agent] -> example-tool:" in output
    assert "What animal?" in output
    assert "[example-tool] -> vision_agent: completed" in output


def test_specialist_passes_trace_callback_to_agent(agents):
    specialist.vision_node(STATE)
    (trace,) = agents[0]["agent"].config["callbacks"]
    assert isinstance(trace, specialist.ToolTrace)
    assert trace.agent_name == "vision_agent"
