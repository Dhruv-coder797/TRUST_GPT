# Generator Module
"""
LLM response generation components.

Components:
- GroqClient: Client for Groq API (OpenAI-compatible chat completions) — primary LLM provider
- OpenAIClient: Client for OpenAI API (fallback or alternative to Groq/FARMI)
- Generator: Main generator class for RAG responses
- Prompt templates for various tasks
"""

from .llm_client import GroqClient, FARMIClient, OpenAIClient, BaseLLMClient, create_llm_client
from .generator import Generator
from .prompts import (
    create_rag_prompt,
    create_fact_check_prompt,
    format_context,
    RAG_PROMPT,
    RAG_PROMPT_CONCISE,
    RAG_PROMPT_DETAILED,
    FACT_CHECK_PROMPT
)

__all__ = [
    'GroqClient',
    'FARMIClient',
    'OpenAIClient',
    'BaseLLMClient',
    'create_llm_client',
    'Generator',
    'create_rag_prompt',
    'create_fact_check_prompt',
    'format_context',
    'RAG_PROMPT',
    'RAG_PROMPT_CONCISE',
    'RAG_PROMPT_DETAILED',
    'FACT_CHECK_PROMPT'
]
