"""Provider-independent model factory.

get_llm() returns a LlamaIndex LLM instance regardless of provider, so the
rest of the app (retriever.py, app.py) never branches on provider name.
Each provider's class comes from its official LlamaIndex integration package.
"""

from __future__ import annotations

import logging
from typing import Literal

from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import LLM

logger = logging.getLogger(__name__)

Provider = Literal["openai", "gemini", "groq", "openrouter"]

# Models shown in the sidebar dropdown per provider. Lists are intentionally
# editable here in one place; "Custom..." lets the user type any future model
# id without code changes (e.g. new OpenAI/Groq/OpenRouter releases).
PROVIDER_MODELS: dict[Provider, list[str]] = {
    "openai": ["gpt-4o", "gpt-4.1", "Other models..."],
    "gemini": ["models/gemini-2.5-pro", "models/gemini-2.5-flash", "Other models..."],
    "groq": ["llama-3.3-70b-versatile", "deepseek-r1-distill-llama-70b", "Other models..."],
    "openrouter": ["openai/gpt-4o", "anthropic/claude-3.5-sonnet", "Other models..."],
}


def get_llm(provider: Provider, model_name: str, api_key: str, **kwargs) -> LLM:
    """Instantiate a LlamaIndex LLM for the given provider/model/key.

    Args:
        provider: One of "openai", "gemini", "groq", "openrouter".
        model_name: Provider-specific model identifier.
        api_key: API key for that provider.
        **kwargs: Forwarded to the underlying LLM constructor (e.g. temperature).

    Returns:
        A llama_index.core.llms.LLM instance usable anywhere the app needs an LLM.
    """
    if provider == "openai":
        from llama_index.llms.openai import OpenAI

        return OpenAI(model=model_name, api_key=api_key, **kwargs)

    if provider == "gemini":
        from llama_index.llms.gemini import Gemini

        return Gemini(model=model_name, api_key=api_key, **kwargs)

    if provider == "groq":
        from llama_index.llms.groq import Groq

        return Groq(model=model_name, api_key=api_key, **kwargs)

    if provider == "openrouter":
        from llama_index.llms.openrouter import OpenRouter

        return OpenRouter(model=model_name, api_key=api_key, **kwargs)

    raise ValueError(f"Unknown provider: {provider}")


from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


def get_embed_model() -> BaseEmbedding:
    return HuggingFaceEmbedding(
        model_name="BAAI/bge-small-en-v1.5"
    )

# def get_embed_model(provider: Provider, api_key: str | None = None) -> BaseEmbedding:
#     """Return an embedding model appropriate to the chat provider.

#     OpenAI/OpenRouter requests use OpenAI's text-embedding-3-small (documented
#     default in llama-index-embeddings-openai). Gemini and Groq don't both ship
#     first-party LlamaIndex embedding integrations with equal maturity, so for
#     those (and as a no-API-key fallback) we use a local HuggingFace embedding
#     model, which requires no external key and runs offline.
#     """
#     if provider in ("openai", "openrouter") and api_key:
#         from llama_index.embeddings.openai import OpenAIEmbedding

#         return OpenAIEmbedding(model="text-embedding-3-small", api_key=api_key)

#     from llama_index.embeddings.huggingface import HuggingFaceEmbedding

#     return HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
