import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OPENAI_API_KEY", "test-key")

import pytest
import torch
from langchain_core.messages import AIMessage, ToolMessage
from PIL import Image

import src.Tools.audio as audio_tools
import src.Tools.image as image_tools
import src.Tools.web_search as search_tools
from src import graph
from src.nodes import specialist, writer
from src.state import Route


class FakeTavily:
    def __init__(self) -> None:
        self.max_results = None
        self.query = None

    def __call__(self, max_results: int) -> "FakeTavily":
        self.max_results = max_results
        return self

    def invoke(self, query: str) -> dict:
        self.query = query
        return {"results": [f"result for {query}"]}


class FakeOpenAI:
    def __init__(self) -> None:
        self.model = None
        self.content = None
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self.create))

    def __call__(self) -> "FakeOpenAI":
        return self

    def create(self, model: str, file) -> SimpleNamespace:
        self.model = model
        self.content = file.read()
        return SimpleNamespace(text="hello world")


class FakeViltModel:
    config = SimpleNamespace(id2label={0: "no", 1: "yes"})

    def __call__(self, **inputs) -> SimpleNamespace:
        return SimpleNamespace(logits=torch.tensor([[0.1, 0.9]]))


class FakeViltProcessor:
    def __init__(self) -> None:
        self.question = None
        self.image_mode = None

    def __call__(self, image, question: str, return_tensors: str) -> dict:
        self.image_mode, self.question = image.mode, question
        return {"pixel_values": "fake"}


class FakeLLM:
    def __init__(self, content: str = "a short report") -> None:
        self.content = content
        self.messages = None

    def invoke(self, messages: list) -> SimpleNamespace:
        self.messages = messages
        return SimpleNamespace(content=self.content)


class FakeAgent:
    def __init__(self, reply: list) -> None:
        self.reply = reply
        self.inputs = None

    def invoke(self, inputs: dict, config=None) -> dict:
        self.inputs = inputs
        self.config = config
        return {"messages": [*inputs["messages"], *self.reply]}


class FakeRouter:
    def __init__(self, *choices: str) -> None:
        self.choices = list(choices)
        self.messages = []

    def invoke(self, messages: list) -> Route:
        self.messages.append(messages)
        choice = self.choices.pop(0)
        task = "" if choice == "writer" else f"task for {choice}"
        return Route(next=choice, reasoning="test", task=task)


@pytest.fixture
def fake_tavily(monkeypatch):
    fake = FakeTavily()
    monkeypatch.setattr(search_tools, "TavilySearch", fake)
    return fake


@pytest.fixture
def fake_openai(monkeypatch):
    fake = FakeOpenAI()
    monkeypatch.setattr(audio_tools, "OpenAI", fake)
    return fake


@pytest.fixture
def fake_vilt(monkeypatch):
    processor = FakeViltProcessor()
    monkeypatch.setattr(image_tools, "load_vision_model", lambda: (processor, FakeViltModel()))
    return processor


@pytest.fixture
def fake_writer_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(writer, "get_writer_llm", lambda: fake)
    return fake


@pytest.fixture
def agents(monkeypatch):
    built = []

    def create_agent(model, tools, system_prompt):
        agent = FakeAgent(tool_then_answer("answer"))
        built.append({"model": model, "tools": tools, "system_prompt": system_prompt, "agent": agent})
        return agent

    monkeypatch.setattr(specialist, "get_subagent_llm", lambda: "model")
    monkeypatch.setattr(specialist, "create_agent", create_agent)
    return built


@pytest.fixture
def use_router(monkeypatch):
    def install(*choices: str) -> FakeRouter:
        router = FakeRouter(*choices)
        monkeypatch.setattr(graph, "get_router", lambda: router)
        return router

    return install


def tool_then_answer(answer: str) -> list:
    return [ToolMessage(content="tool output", tool_call_id="1"), AIMessage(content=answer)]


@pytest.fixture
def audio_file(tmp_path: Path) -> Path:
    path = tmp_path / "clip.mp3"
    path.write_bytes(b"fake audio bytes")
    return path


@pytest.fixture
def image_file(tmp_path: Path) -> Path:
    path = tmp_path / "photo.png"
    Image.new("L", (8, 8), color=128).save(path)
    return path