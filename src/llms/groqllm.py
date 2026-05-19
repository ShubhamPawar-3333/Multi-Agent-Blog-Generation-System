"""
LLM provider configuration — Groq with dual model strategy.
"""

import os
from langchain_groq import ChatGroq
from src.utils.logger import get_logger

logger = get_logger("groq_llm")

class GroqLLM:
    """
    Dual LLM configuration for the blog generation pipeline.
    
    - fast_llm: LLaMA 3.1 8B — used for structural tasks (outline, title)
    - quality_llm: LLaMA 3.3 70B — used for quality-critical tasks (sections, review)
    """

    def __init__(self, api_key: str | None = None):
        self.groq_api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            raise ValueError("Groq API key is required. Provide it via the frontend or set GROQ_API_KEY.")

    def get_llm(self, model_name: str) -> ChatGroq:
        """Create a ChatGroq instance for the specified model."""
        try:
            llm = ChatGroq(
                api_key=self.groq_api_key,
                model_name=model_name,
            )
            logger.info("LLM initialized: %s", model_name)
            return llm
        except Exception as e:
            logger.error("Failed to initialize LLM %s: %s", model_name, e)
            raise ValueError(f"Failed to initialize LLM {model_name}: {e}") from e

    def fast_llm(self) -> ChatGroq:
        """8B model for speed-critical tasks (outline, title)."""
        return self.get_llm("llama-3.1-8b-instant")

    def quality_llm(self) -> ChatGroq:
        """70B model for quality-critical tasks (sections, review, translation)."""
        return self.get_llm("llama-3.3-70b-versatile")