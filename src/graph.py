from datetime import date
from functools import cache
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from src.llm import load_llm
from src.nodes.specialist import audio_node, research_node, vision_node
from src.nodes.writer import writer_node
from src.prompts import SUPERVISOR_PROMPT
from src.state import MAState, Route
from src.utils import say

MAX_STEPS = 6
AGENTS = ["audio_agent", "vision_agent", "research_agent"]
FILES = {"audio_agent": "audio_path", "vision_agent": "image_path"}


@cache
def get_router():
    return load_llm(temperature=0).with_structured_output(Route)


def status(state: MAState) -> str:
    results = state.get("results", {})
    lines = [
        f"User request: {state['user_request']}",
        f"Audio file: {state.get('audio_path', 'none')}",
        f"Image file: {state.get('image_path', 'none')}",
    ]
    for name in AGENTS:
        lines.append(f"{name} result: {results.get(name, 'not yet')}")
    return "\n".join(lines)


def supervisor_node(state: MAState) -> Command[Literal["audio_agent", "vision_agent", "research_agent", "writer"]]:
    steps = state.get("steps", 0)
    if steps >= MAX_STEPS:
        say("supervisor", f"-> writer: reached the {MAX_STEPS}-step limit.")
        return Command(goto="writer")

    decision = get_router().invoke([
        SystemMessage(content=SUPERVISOR_PROMPT.format(today=date.today())),
        HumanMessage(content=status(state)),
    ])

    next_agent = decision.next
    if next_agent in state.get("results", {}):
        say("supervisor", f"-> writer: {next_agent} has already run.")
        next_agent = "writer"
    elif next_agent in FILES and not state.get(FILES[next_agent]):
        say("supervisor", f"-> writer: {next_agent} has no file to work on.")
        next_agent = "writer"
    else:
        say("supervisor", f"-> {next_agent}: {decision.reasoning}")
        if next_agent != "writer":
            say("supervisor", f"task for {next_agent}: {decision.task}")
    return Command(goto=next_agent, update={"task": decision.task, "steps": steps + 1})


def build_graph():
    graph = StateGraph(MAState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("audio_agent", audio_node)
    graph.add_node("vision_agent", vision_node)
    graph.add_node("research_agent", research_node)
    graph.add_node("writer", writer_node)
    graph.add_edge(START, "supervisor")
    for name in AGENTS:
        graph.add_edge(name, "supervisor")
    graph.add_edge("writer", END)
    return graph.compile()