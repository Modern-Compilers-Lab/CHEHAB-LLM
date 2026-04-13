"""
Modular LLM provider configuration using LangChain.
Supports: OpenAI, Anthropic, Groq, OpenRouter, and vLLM.
"""
import os
from typing import Optional, Dict, Any
from langchain_core.language_models.chat_models import BaseChatModel


class LLMProviderFactory:
    """Factory for creating LLM provider instances."""
    
    SUPPORTED_PROVIDERS = ["openai", "anthropic", "groq", "openrouter", "vllm"]
    
    @staticmethod
    def create_llm(
        provider: str,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 500,
        **kwargs
    ) -> BaseChatModel:
        """Create an LLM instance based on the provider.
        
        Args:
            provider: Provider name (openai, anthropic, groq, openrouter, vllm)
            model: Model name/identifier
            api_key: API key (if None, reads from environment)
            base_url: Base URL for API (for vLLM and OpenRouter)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional provider-specific arguments
            
        Returns:
            Configured LangChain ChatModel instance
            
        Raises:
            ValueError: If provider is not supported
            ImportError: If required package is not installed
        """
        provider = provider.lower()
        
        if provider not in LLMProviderFactory.SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported provider: {provider}. "
                f"Supported: {LLMProviderFactory.SUPPORTED_PROVIDERS}"
            )
        
        if provider == "openai":
            return LLMProviderFactory._create_openai(
                model, api_key, temperature, max_tokens, **kwargs
            )
        elif provider == "anthropic":
            return LLMProviderFactory._create_anthropic(
                model, api_key, temperature, max_tokens, **kwargs
            )
        elif provider == "groq":
            return LLMProviderFactory._create_groq(
                model, api_key, temperature, max_tokens, **kwargs
            )
        elif provider == "openrouter":
            return LLMProviderFactory._create_openrouter(
                model, api_key, base_url, temperature, max_tokens, **kwargs
            )
        elif provider == "vllm":
            return LLMProviderFactory._create_vllm(
                model, base_url, temperature, max_tokens, **kwargs
            )
    
    @staticmethod
    def _create_openai(
        model: str,
        api_key: Optional[str],
        temperature: float,
        max_tokens: int,
        **kwargs
    ) -> BaseChatModel:
        """Create OpenAI ChatModel."""
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise ImportError(
                "Please install langchain-openai: "
                "pip install langchain-openai"
            )
        
        return ChatOpenAI(
            model=model,
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
    
    @staticmethod
    def _create_anthropic(
        model: str,
        api_key: Optional[str],
        temperature: float,
        max_tokens: int,
        **kwargs
    ) -> BaseChatModel:
        """Create Anthropic ChatModel."""
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError:
            raise ImportError(
                "Please install langchain-anthropic: "
                "pip install langchain-anthropic"
            )
        
        return ChatAnthropic(
            model=model,
            api_key=api_key or os.getenv("ANTHROPIC_API_KEY"),
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
    
    @staticmethod
    def _create_groq(
        model: str,
        api_key: Optional[str],
        temperature: float,
        max_tokens: int,
        **kwargs
    ) -> BaseChatModel:
        """Create Groq ChatModel."""
        try:
            from langchain_groq import ChatGroq
        except ImportError:
            raise ImportError(
                "Please install langchain-groq: "
                "pip install langchain-groq"
            )
        
        return ChatGroq(
            model=model,
            api_key=api_key or os.getenv("GROQ_API_KEY"),
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
    
    @staticmethod
    def _create_openrouter(
        model: str,
        api_key: Optional[str],
        base_url: Optional[str],
        temperature: float,
        max_tokens: int,
        **kwargs
    ) -> BaseChatModel:
        """Create OpenRouter ChatModel (uses OpenAI-compatible API)."""
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise ImportError(
                "Please install langchain-openai: "
                "pip install langchain-openai"
            )
        
        return ChatOpenAI(
            model=model,
            api_key=api_key or os.getenv("OPENROUTER_API_KEY"),
            base_url=base_url or "https://openrouter.ai/api/v1",
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
    
    @staticmethod
    def _create_vllm(
        model: str,
        base_url: Optional[str],
        temperature: float,
        max_tokens: int,
        **kwargs
    ) -> BaseChatModel:
        """Create vLLM ChatModel (uses OpenAI-compatible API)."""
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise ImportError(
                "Please install langchain-openai: "
                "pip install langchain-openai"
            )
        
        if not base_url:
            base_url = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
        
        return ChatOpenAI(
            model=model,
            base_url=base_url,
            api_key="EMPTY",  # vLLM doesn't require API key
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )


class ProviderConfig:
    """Configuration helper for LLM providers."""
    
    # Default models for each provider
    DEFAULT_MODELS = {
        "openai": "gpt-4-turbo-preview",
        "anthropic": "claude-3-sonnet-20240229",
        "groq": "mixtral-8x7b-32768",
        "openrouter": "openai/gpt-4-turbo-preview",
        "vllm": "local-model"
    }
    
    @staticmethod
    def get_default_model(provider: str) -> str:
        """Get the default model for a provider."""
        return ProviderConfig.DEFAULT_MODELS.get(
            provider.lower(),
            "gpt-4-turbo-preview"
        )
    
    @staticmethod
    def get_env_var_name(provider: str) -> str:
        """Get the environment variable name for a provider's API key."""
        env_vars = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "groq": "GROQ_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
            "vllm": "VLLM_BASE_URL"
        }
        return env_vars.get(provider.lower(), f"{provider.upper()}_API_KEY")
