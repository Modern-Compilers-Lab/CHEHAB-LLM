"""
CoT Data Generation for E-Graph Optimizations

LangChain-based package for generating chain-of-thought training data
with support for multiple LLM providers.

Supports two generation strategies:
- Rationalization: LLM explains a given (ground truth) optimization decision
- Rejection Sampling: LLM independently decides, only accepted if matches ground truth
"""

from .cot_generator_rationalization import (
    LLMCoTGenerator,  # Backward compatibility alias
    RationalizationCoTGenerator,
)
from .cot_generator_rejection import RejectionSamplingCoTGenerator
from .cot_generator_base import BaseCoTGenerator, create_cot_generator
from .dataset_builder import DatasetBuilder
from .llm_providers import LLMProviderFactory, ProviderConfig

__all__ = [
    # Generator classes
    'BaseCoTGenerator',
    'RationalizationCoTGenerator',
    'RejectionSamplingCoTGenerator',
    'LLMCoTGenerator',  # Backward compatibility
    'create_cot_generator',
    # Dataset building
    'DatasetBuilder',
    # LLM providers
    'LLMProviderFactory',
    'ProviderConfig'
]
__version__ = '2.1.0'
