import pytest

from chehab_agent.providers import (
    MissingApiKeyError,
    UnsupportedProviderError,
    resolve_model,
)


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


@pytest.fixture
def _clean_compat_env(monkeypatch):
    for key in (
        "CHEHAB_LLM_BASE_URL",
        "CHEHAB_LLM_API_KEY",
        "OPENAI_COMPAT_BASE_URL",
        "OPENAI_COMPAT_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)


def test_openai_compat_requires_base_url(_clean_compat_env):
    with pytest.raises(MissingApiKeyError, match="CHEHAB_LLM_BASE_URL"):
        resolve_model("openai-compat:gemini-3-flash")


def test_openai_compat_requires_api_key(_clean_compat_env, monkeypatch):
    monkeypatch.setenv("CHEHAB_LLM_BASE_URL", "http://127.0.0.1:8045/v1")
    with pytest.raises(MissingApiKeyError, match="CHEHAB_LLM_API_KEY"):
        resolve_model("openai-compat:gemini-3-flash")


def test_openai_compat_builds_model(_clean_compat_env, monkeypatch):
    monkeypatch.setenv("CHEHAB_LLM_BASE_URL", "http://127.0.0.1:8045/v1")
    monkeypatch.setenv("CHEHAB_LLM_API_KEY", "sk-test")
    model = resolve_model("openai-compat:gemini-3-flash")
    # Not a passthrough string; it's a configured OpenAIChatModel instance.
    assert not isinstance(model, str)
    assert getattr(model, "model_name", None) == "gemini-3-flash"
    provider = getattr(model, "_provider", None) or getattr(model, "provider", None)
    base_url = str(getattr(provider, "base_url", ""))
    assert "127.0.0.1:8045" in base_url


def test_local_alias_resolves_to_openai_compat(_clean_compat_env, monkeypatch):
    monkeypatch.setenv("CHEHAB_LLM_BASE_URL", "http://127.0.0.1:8045/v1")
    monkeypatch.setenv("CHEHAB_LLM_API_KEY", "sk-test")
    model = resolve_model("local:gemini-3-flash")
    assert getattr(model, "model_name", None) == "gemini-3-flash"
