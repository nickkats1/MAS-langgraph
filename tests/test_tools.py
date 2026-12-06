import src.Tools.web_search as search_tools
from src.Tools.audio import transcribe_audio
from src.Tools.image import vision_qa
from src.Tools.web_search import search


class FakeDuckDuckGo:
    def __init__(self, max_results):
        self.max_results = max_results

    def invoke(self, query):
        return f"duckduckgo result for {query}"


def broken(max_results):
    raise RuntimeError("no API key")


def test_search_uses_tavily_with_five_results(fake_tavily):
    assert search.invoke({"query": "nvidia news"}) == "{'results': ['result for nvidia news']}"
    assert fake_tavily.query == "nvidia news"
    assert fake_tavily.max_results == 5


def test_search_falls_back_to_duckduckgo(monkeypatch):
    monkeypatch.setattr(search_tools, "TavilySearch", broken)
    monkeypatch.setattr(search_tools, "DuckDuckGoSearchResults", FakeDuckDuckGo)
    assert search.invoke({"query": "x"}) == "duckduckgo result for x"


def test_search_uses_duckduckgo_when_tavily_not_installed(monkeypatch):
    monkeypatch.setattr(search_tools, "TavilySearch", None)
    monkeypatch.setattr(search_tools, "DuckDuckGoSearchResults", FakeDuckDuckGo)
    assert search.invoke({"query": "x"}) == "duckduckgo result for x"


def test_search_error_is_returned_as_text(monkeypatch):
    monkeypatch.setattr(search_tools, "TavilySearch", broken)
    monkeypatch.setattr(search_tools, "DuckDuckGoSearchResults", broken)
    assert search.invoke({"query": "x"}) == "Web search failed: no API key"


def test_transcribe_audio_sends_file_to_whisper(fake_openai, audio_file):
    assert transcribe_audio.invoke({"file_path": str(audio_file)}) == "hello world"
    assert fake_openai.model == "whisper-1"
    assert fake_openai.content == b"fake audio bytes"


def test_vision_qa_converts_image_to_rgb(fake_vilt, image_file):
    answer = vision_qa.invoke({"image_path": str(image_file), "question": "Is it grey?"})
    assert answer == "yes"
    assert fake_vilt.question == "Is it grey?"
    assert fake_vilt.image_mode == "RGB"