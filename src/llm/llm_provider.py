from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from loguru import logger

from src.config.settings import settings


class LLMProvider:
    """
    Creates chat models with the same sampling settings for every provider, so model
    comparisons are not confounded by provider defaults (Anthropic's default temperature
    is 1.0, OpenAI's client default is 0.7).
    """

    @staticmethod
    def get_model(model_identifier: str, temperature: float | None = 0.0, max_tokens: int = 4096,
                  seed: int | None = None) -> BaseChatModel:
        logger.info(f"Initializing LLM '{model_identifier}' (temperature={temperature}, max_tokens={max_tokens})")
        sampling: dict[str, Any] = {"max_tokens": max_tokens}
        if temperature is not None:
            sampling["temperature"] = temperature

        if model_identifier.startswith(("gpt-", "o1-", "o3-", "o4-")):
            _require(settings.openai_api_key, "OPENAI_API_KEY")
            extra = {"seed": seed} if seed is not None else {}
            return ChatOpenAI(api_key=settings.openai_api_key, model=model_identifier, **sampling, **extra)

        if model_identifier.startswith("claude-"):
            _require(settings.anthropic_api_key, "ANTHROPIC_API_KEY")
            return ChatAnthropic(api_key=settings.anthropic_api_key, model_name=model_identifier,
                                 timeout=None, stop=None, **sampling)

        if "/" in model_identifier:  # OpenRouter: "provider/model"
            _require(settings.openrouter_api_key, "OPENROUTER_API_KEY")
            extra = {"seed": seed} if seed is not None else {}
            return ChatOpenAI(api_key=settings.openrouter_api_key, base_url="https://openrouter.ai/api/v1",
                              model=model_identifier, **sampling, **extra)

        raise ValueError(f"Unknown model identifier format: '{model_identifier}'.")


def _require(value: str | None, name: str):
    if not value:
        raise ValueError(f"{name} is required for this model; set it in .env.")
