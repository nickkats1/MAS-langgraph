import os
from typing import Literal, cast, get_args

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

Provider = Literal[
    "openai", 
    "anthropic", 
    "google_genai", 
    "groq", 
    "ollama"
]

DEFAULT_MODELS: dict[Provider, str] = {
    "openai": "gpt-4o",
    "anthropic": "claude-sonnet-5-5",
    "google_genai": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
    "ollama": "llama3.1",
}


def load_llm(
    provider: Provider | None = None,
    model: str | None = None,
    temperature: float = 0.3,
    max_tokens: int | None = None,
) -> BaseChatModel:
    name = provider or os.environ.get("LLM_PROVIDER", "openai")
    if name not in get_args(Provider):
        raise ValueError(f"Unknown provider {name!r}; expected one of {get_args(Provider)}")
    model = model or os.environ.get("LLM_MODEL") or DEFAULT_MODELS[cast(Provider, name)]
    if max_tokens:
        return init_chat_model(model, model_provider=name, temperature=temperature, max_tokens=max_tokens)
    return init_chat_model(model, model_provider=name, temperature=temperature)