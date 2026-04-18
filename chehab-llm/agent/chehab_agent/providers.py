"""Provider-agnostic model resolution for PydanticAI.

Accepted forms (PydanticAI's native string format plus our extensions):
- ``anthropic:<model-id>``  (default: ``anthropic:claude-opus-4-6``)
- ``openai:<model-id>``
- ``google-gla:<model-id>`` or ``gemini:<model-id>`` (alias)
- ``openrouter:<provider>/<model-id>`` (routed through OpenRouter's OpenAI-compatible API)
- ``openai-compat:<model-id>`` or ``local:<model-id>`` (alias) — any
  OpenAI-compatible endpoint (local gateway, proxy, vLLM, etc.) configured via
  ``CHEHAB_LLM_BASE_URL`` + ``CHEHAB_LLM_API_KEY``.

The resolver returns either the raw string (PydanticAI will instantiate the
model lazily) or a configured ``OpenAIChatModel`` instance for routed/compatible
providers. The caller can pass either directly to ``Agent(model=...)``.

Env vars:
- ``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY`` / ``GOOGLE_API_KEY`` for native
  providers (read by PydanticAI / underlying SDKs).
- ``OPENROUTER_API_KEY`` for OpenRouter (required when using ``openrouter:...``).
- ``OPENROUTER_BASE_URL`` optional override (defaults to OpenRouter's public URL).
- ``CHEHAB_LLM_BASE_URL`` + ``CHEHAB_LLM_API_KEY`` for ``openai-compat:...``
  (required). ``OPENAI_COMPAT_BASE_URL`` / ``OPENAI_COMPAT_API_KEY`` are
  accepted as fallbacks.
"""

from __future__ import annotations

import os
from typing import Any

_ALIASES = {
    "gemini": "google-gla",
    "google": "google-gla",
    "local": "openai-compat",
}

_SUPPORTED_PREFIXES = {
    "anthropic",
    "openai",
    "google-gla",
    "openrouter",
    "openai-compat",
}

_OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class UnsupportedProviderError(ValueError):
    pass


class MissingApiKeyError(RuntimeError):
    pass


def _build_openai_chat_model(model_id: str, *, base_url: str, api_key: str) -> Any:
    """Construct a PydanticAI ``OpenAIChatModel`` pointed at an OpenAI-compatible endpoint.

    Imports are deferred so providers.py stays importable even if pydantic-ai
    isn't installed in the current interpreter (e.g. static analysis).
    """
    try:
        from pydantic_ai.models.openai import OpenAIChatModel
    except ImportError:  # pragma: no cover - older pydantic-ai fallback
        from pydantic_ai.models.openai import OpenAIModel as OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    return OpenAIChatModel(
        model_name=model_id,
        provider=OpenAIProvider(base_url=base_url, api_key=api_key),
    )


def _build_openrouter_model(model_id: str) -> Any:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise MissingApiKeyError(
            "OPENROUTER_API_KEY is not set. Add it to your environment or .env file."
        )
    base_url = os.environ.get("OPENROUTER_BASE_URL", _OPENROUTER_DEFAULT_BASE_URL)
    return _build_openai_chat_model(model_id, base_url=base_url, api_key=api_key)


def _build_openai_compat_model(model_id: str) -> Any:
    base_url = os.environ.get("CHEHAB_LLM_BASE_URL") or os.environ.get(
        "OPENAI_COMPAT_BASE_URL"
    )
    api_key = os.environ.get("CHEHAB_LLM_API_KEY") or os.environ.get(
        "OPENAI_COMPAT_API_KEY"
    )
    if not base_url:
        raise MissingApiKeyError(
            "CHEHAB_LLM_BASE_URL is not set. Point it at your OpenAI-compatible endpoint "
            "(e.g. http://127.0.0.1:8045/v1) via the environment or .env file."
        )
    if not api_key:
        raise MissingApiKeyError(
            "CHEHAB_LLM_API_KEY is not set. Provide the gateway's API key via the "
            "environment or .env file."
        )
    return _build_openai_chat_model(model_id, base_url=base_url, api_key=api_key)


def requires_gemini_schema_compat(model_string: str) -> bool:
    """Return True when the target model is served by Gemini.

    Gemini's function-declaration schema rejects ``enum`` on non-STRING
    properties (among other JSON Schema features), so MCP tool schemas
    that use e.g. ``Literal[0, 1]`` need post-processing. This catches
    both native (``google-gla:gemini-*``, ``gemini:...``) and routed
    (``openai-compat:gemini-*``, ``openrouter:google/gemini-*``)
    configurations.
    """
    if ":" not in model_string:
        return False
    provider, _, model_id = model_string.partition(":")
    provider = _ALIASES.get(provider.strip().lower(), provider.strip().lower())
    model_id = model_id.strip().lower()
    if provider == "google-gla":
        return True
    if provider == "openrouter" and model_id.startswith("google/"):
        return True
    if provider == "openai-compat" and model_id.startswith("gemini"):
        return True
    return False


def resolve_model(model_string: str) -> Any:
    """Normalize a user-supplied model string and return either the canonical
    PydanticAI model string or a configured model instance.

    Examples:
        >>> resolve_model("anthropic:claude-opus-4-6")
        'anthropic:claude-opus-4-6'
        >>> resolve_model("gemini:gemini-1.5-pro")
        'google-gla:gemini-1.5-pro'
        >>> resolve_model("openrouter:anthropic/claude-3.5-sonnet")  # doctest: +SKIP
        OpenAIChatModel(model_name='anthropic/claude-3.5-sonnet', ...)
        >>> resolve_model("openai-compat:gemini-3-flash")  # doctest: +SKIP
        OpenAIChatModel(model_name='gemini-3-flash', ...)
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
    if provider == "openai-compat":
        return _build_openai_compat_model(model_id)
    return f"{provider}:{model_id}"
