"""Provider registry; adapters register themselves on import."""

from __future__ import annotations

from typing import Any

from .base import ProviderAdapter, UnknownProviderError

_REGISTRY: dict[str, ProviderAdapter] = {}


def register_adapter(adapter: ProviderAdapter) -> None:
    _REGISTRY[adapter.name] = adapter


def get_adapter(name: str) -> ProviderAdapter:
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise UnknownProviderError(
            f"Unknown provider {name!r}. Registered: {sorted(_REGISTRY)}"
        ) from exc


def list_adapters() -> list[dict[str, Any]]:
    """Return a summary suitable for a provider picker in the UI.

    Includes each adapter's curated model menu so the frontend can
    populate a dependent model dropdown without a second round-trip.
    """
    return [
        {
            "name": a.name,
            "label": a.label,
            "default_model": a.default_model,
            "supports_mcp": a.supports_mcp,
            "models": [
                {"id": m.id, "label": m.label, "notes": m.notes}
                for m in getattr(a, "models", ()) or ()
            ],
        }
        for a in sorted(_REGISTRY.values(), key=lambda x: x.name)
    ]
