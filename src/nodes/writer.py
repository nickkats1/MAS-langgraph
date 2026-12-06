from functools import cache

from langchain_core.messages import HumanMessage, SystemMessage

from src.llm import load_llm
from src.prompts import WRITER_PROMPT
from src.state import MAState


@cache
def get_writer_llm():
    return load_llm(temperature=0.7)


def writer_node(state: MAState) -> dict:
    parts = [f"User request:\n{state['user_request']}"]
    parts += [f"{name}:\n{content}" for name, content in state.get("results", {}).items()]
    response = get_writer_llm().invoke([
        SystemMessage(content=WRITER_PROMPT),
        HumanMessage(content="\n\n".join(parts)),
    ])
    return {"final_report": response.content}