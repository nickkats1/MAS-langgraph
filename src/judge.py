import os

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.llm import load_llm
from src.prompts import JUDGE_PROMPT
from src.state import MAState

JUDGE_PROVIDER = "groq"
JUDGE_MODEL = "qwen/qwen3.8-27b"


class Judgment(BaseModel):
    answers_request: int = Field(ge=1, le=5, description="How well the report addresses the request, from 1 (complete failure) to 5 (perfect).")
    supported_by_results: bool = Field(description="Are factual claims supported by the specialist results?")
    missing_or_incomplete: list[str] = Field(description="Specific missing or incomplete request parts; empty if none.")
    explanation: str = Field(description="Briefly explain the verdict and relevant uncertainty in under three sentences.")


def judge_report(state: MAState) -> Judgment:
    if not state.get("final_report"):
        raise ValueError("A final report is required before judging.")
    if os.environ.get("LLM_PROVIDER", "openai") == JUDGE_PROVIDER:
        raise ValueError("Choose an agent provider different from the judge provider.")

    parts = [f"User request:\n{state['user_request']}"]
    for name, content in state.get("results", {}).items():
        parts.append(f"{name}:\n{content}")
    parts.append(f"Final report:\n{state['final_report']}")

    judge = load_llm(provider=JUDGE_PROVIDER, model=JUDGE_MODEL, temperature=0, max_tokens=900)
    judge = judge.with_structured_output(Judgment, method="json_schema")
    return judge.invoke([
        SystemMessage(content=JUDGE_PROMPT),
        HumanMessage(content="\n\n".join(parts)),
    ])