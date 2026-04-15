import pytest

from chehab_agent.providers import UnsupportedProviderError, resolve_model


def test_anthropic_passthrough():
    assert resolve_model("anthropic:claude-opus-4-6") == "anthropic:claude-opus-4-6"


def test_openai_passthrough():
    assert resolve_model("openai:gpt-4o") == "openai:gpt-4o"


def test_gemini_alias_normalizes_to_google_gla():
    assert resolve_model("gemini:gemini-1.5-pro") == "google-gla:gemini-1.5-pro"
    assert resolve_model("google:gemini-1.5-pro") == "google-gla:gemini-1.5-pro"


def test_missing_colon_rejected():
    with pytest.raises(UnsupportedProviderError):
        resolve_model("claude-opus-4-6")


def test_missing_model_id_rejected():
    with pytest.raises(UnsupportedProviderError):
        resolve_model("anthropic:")


def test_unknown_provider_rejected():
    with pytest.raises(UnsupportedProviderError):
        resolve_model("mistral:large")
