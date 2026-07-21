"""Shared chat-model construction for Inventory Agent graphs."""

from langchain_openai import ChatOpenAI

from ..config import ModelConfig


def build_chat_model(model_config: ModelConfig) -> ChatOpenAI:
    """Create an OpenAI-compatible chat model from config."""
    return ChatOpenAI(
        model=model_config.name,
        api_key=model_config.api_key_never_null,
        base_url=model_config.url,
        temperature=model_config.temperature,
        max_retries=model_config.max_retries,
        timeout=model_config.timeout,
    )
