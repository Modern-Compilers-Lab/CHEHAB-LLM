"""Provider-agnostic model resolution for PydanticAI.

Accepted forms (PydanticAI's native string format):
- ``anthropic:<model-id>``  (default: ``anthropic:claude-opus-4-6``)
- ``openai:<model-id>``
- ``google-gla:<model-id>`` or ``gemini:<model-id>`` (alias)
- ``openrouter:<provider>/<model-id>`` (routed through OpenRouter's OpenAI-compatible API)

The resolver returns either the raw string (PydanticAI will instantiate the
model lazily) or a configured ``OpenAIModel`` instance for OpenRouter. The
caller can pass either directly to ``Agent(model=...)``.

Env vars:
- ``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY`` / ``GOOGLE_API_KEY`` for native
  providers (read by PydanticAI / underlying SDKs).
- ``OPENROUTER_API_KEY`` for OpenRouter (required when using ``openrouter:...``).
- ``OPENROUTER_BASE_URL`` optional override (defaults to OpenRouter's public URL).
"""

from __future__ import annotations

import os
from typing import Any

_ALIASES = {
    "gemini": "google-gla",
    "google": "google-gla",
}

_SUPPORTED_PREFIXES = {"anthropic", "openai", "google-gla", "openrouter"}

_OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class UnsupportedProviderError(ValueError):
    pass


class MissingApiKeyError(RuntimeError):
    pass


def _build_openrouter_model(model_id: str) -> Any:
    """Return a PydanticAI ``OpenAIModel`` pointed at OpenRouter."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise MissingApiKeyError(
            "OPENROUTER_API_KEY is not set. Add it to your environment or .env file."
        )
    base_url = os.environ.get("OPENROUTER_BASE_URL", _OPENROUTER_DEFAULT_BASE_URL)

    # Imports are deferred so providers.py stays importable even if pydantic-ai
    # isn't installed in the current interpreter (e.g. static analysis).
    from pydantic_ai.models.openai import OpenAIModel
    from pydantic_ai.providers.openai import OpenAIProvider

    return OpenAIModel(
        model_name=model_id,
        provider=OpenAIProvider(base_url=base_url, api_key=api_key),
    )


def resolve_model(model_string: str) -> Any:
    """Normalize a user-supplied model string and return either the canonical
    PydanticAI model string or a configured model instance.

    Examples:
        >>> resolve_model("anthropic:claude-opus-4-6")
        'anthropic:claude-opus-4-6'
        >>> resolve_model("gemini:gemini-1.5-pro")
        'google-gla:gemini-1.5-pro'
        >>> resolve_model("openrouter:anthropic/claude-3.5-sonnet")  # doctest: +SKIP
        OpenAIModel(model_name='anthropic/claude-3.5-sonnet', ...)
    """
    if ":" not in model_string:
        raise UnsupportedProviderError(
            f"Model string {model_string!r} must be of the form 'provider:model-id'"
        )
    provider, _, model_id = model_string.partition(":")
    provider = provider.strip().lower()
    model_id = model_id.strip()
    if not model_id:
        raise UnsupportedProviderError(f"Model id missing in {model_string!r}")
    provider = _ALIASES.get(provider, provider)
    if provider not in _SUPPORTED_PREFIXES:
        raise UnsupportedProviderError(
            f"Provider {provider!r} not supported. Use one of: {sorted(_SUPPORTED_PREFIXES)} "
            f"(aliases: {sorted(_ALIASES)})"
        )
    if provider == "openrouter":
        return _build_openrouter_model(model_id)
    return f"{provider}:{model_id}"
