"""Provider-agnostic model resolution for PydanticAI.

Accepted forms (PydanticAI's native string format):
- ``anthropic:<model-id>``  (default: ``anthropic:claude-opus-4-6``)
- ``openai:<model-id>``
- ``google-gla:<model-id>`` or ``gemini:<model-id>`` (alias)

The resolver returns either the raw string (PydanticAI will instantiate the
model lazily) or a KnownModelName-shaped string. We keep it as ``str`` so the
caller can pass it directly to ``Agent(model=...)``.
"""

from __future__ import annotations

_ALIASES = {
    "gemini": "google-gla",
    "google": "google-gla",
}

_SUPPORTED_PREFIXES = {"anthropic", "openai", "google-gla"}


class UnsupportedProviderError(ValueError):
    pass


def resolve_model(model_string: str) -> str:
    """Normalize a user-supplied model string into PydanticAI's canonical form.

    Examples:
        >>> resolve_model("anthropic:claude-opus-4-6")
        'anthropic:claude-opus-4-6'
        >>> resolve_model("gemini:gemini-1.5-pro")
        'google-gla:gemini-1.5-pro'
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
    return f"{provider}:{model_id}"
