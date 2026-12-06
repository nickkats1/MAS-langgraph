from datetime import date
from functools import cache

from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, ToolMessage

from src.llm import load_llm
from src.prompts import AUDIO_AGENT_PROMPT, RESEARCH_AGENT_PROMPT, VISION_AGENT_PROMPT
from src.state import MAState
from src.Tools.audio import transcribe_audio
from src.Tools.image import vision_qa
from src.Tools.web_search import search
from src.utils import say

TOOL_RULE = "\nYou MUST call your tool before answering."
NO_TOOL_RESULT = "The agent did not call its tool; no tool result is available."


class ToolTrace(BaseCallbackHandler):
    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.calls = {}

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        tool_name = (serialized or {}).get("name", "unknown tool")
        self.calls[run_id] = tool_name
        say(self.agent_name, f"-> {tool_name}: {input_str}")

    def on_tool_end(self, output, *, run_id, **kwargs):
        tool_name = self.calls.pop(run_id, "unknown tool")
        status = "failed" if getattr(output, "status", None) == "error" else "completed"
        say(tool_name, f"-> {self.agent_name}: {status}")

    def on_tool_error(self, error, *, run_id, **kwargs):
        tool_name = self.calls.pop(run_id, "unknown tool")
        say(tool_name, f"-> {self.agent_name}: failed ({error})")


@cache
def get_subagent_llm():
    return load_llm(temperature=0.3)


def specialist_node(prompt: str, tools: list, name: str):
    def node(state: MAState) -> dict:
        system_prompt = prompt.replace("{today}", date.today().strftime("%B %d, %Y"))
        agent = create_agent(model=get_subagent_llm(), tools=tools, system_prompt=system_prompt)
        messages = agent.invoke(
            {"messages": [HumanMessage(content=state["task"])]},
            config={"callbacks": [ToolTrace(name)]},
        )["messages"]
        if not any(isinstance(m, ToolMessage) for m in messages):
            say(name, "-> supervisor: no tool was called")
            return {"results": {name: NO_TOOL_RESULT}}
        say(name, "-> supervisor: result ready")
        return {"results": {name: messages[-1].content}}

    return node


audio_node = specialist_node(AUDIO_AGENT_PROMPT + TOOL_RULE, [transcribe_audio], "audio_agent")
vision_node = specialist_node(VISION_AGENT_PROMPT + TOOL_RULE, [vision_qa], "vision_agent")
research_node = specialist_node(RESEARCH_AGENT_PROMPT, [search], "research_agent")