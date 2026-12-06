import pytest

from src import llm


@pytest.fixture
def calls(monkeypatch):
    recorded = []
    monkeypatch.setattr(llm, "init_chat_model", lambda model, **kwargs: recorded.append((model, kwargs)))
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    return recorded


def test_defaults_to_openai(calls):
    llm.load_llm()
    assert calls == [("gpt-4o", {"model_provider": "openai", "temperature": 0.3})]


def test_provider_from_env_uses_its_default_model(calls, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    llm.load_llm(temperature=0.7)
    assert calls == [(llm.DEFAULT_MODELS["anthropic"], {"model_provider": "anthropic", "temperature": 0.7})]


def test_model_from_env_overrides_default(calls, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    llm.load_llm()
    assert calls[0][0] == "gpt-4o-mini"


def test_arguments_override_env(calls, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "something-else")
    llm.load_llm("groq", "llama-3.1-8b-instant", 0.2)
    assert calls == [("llama-3.1-8b-instant", {"model_provider": "groq", "temperature": 0.2})]


def test_max_tokens_is_passed_when_set(calls):
    llm.load_llm(max_tokens=900)
    assert calls == [("gpt-4o", {"model_provider": "openai", "temperature": 0.3, "max_tokens": 900})]


def test_unknown_provider_raises(calls):
    with pytest.raises(ValueError, match="Unknown provider"):
        llm.load_llm("nope")
    assert calls == []