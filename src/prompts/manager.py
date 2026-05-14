"""
PromptManager — Production prompt loading, caching, and serving.

Loads prompt templates from the filesystem, assembles ChatPromptTemplates
with proper system/human message separation, injects few-shot examples,
and caches compiled templates for performance.
"""

import json
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from langchain_core.prompts import ChatPromptTemplate
from src.utils.logger import get_logger

logger = get_logger("prompt_manager")

TEMPLATES_DIR = Path(__file__).parent / "templates"


@dataclass(frozen=True)
class PromptConfig:
    """Immutable configuration for a single prompt template."""
    name: str
    version: str
    model_target: str           # "fast" or "quality"
    temperature: float
    max_tokens: int
    output_schema: Optional[str]
    description: str = ""


class PromptManager:
    """
    Loads and caches prompt templates from the filesystem.
    
    Usage:
        pm = PromptManager()
        prompt, config = pm.get("outline_generation")
        prompt, config = pm.get("section_generation", variant="rewrite")
    """

    def __init__(self, templates_dir: Optional[Path] = None):
        self._templates_dir = templates_dir or TEMPLATES_DIR
        self._cache: dict[str, tuple[ChatPromptTemplate, PromptConfig]] = {}
        logger.info("PromptManager initialized with templates_dir=%s", self._templates_dir)

    def get(self, node_name: str, variant: str = "default") -> tuple[ChatPromptTemplate, PromptConfig]:
        """
        Load and return a (ChatPromptTemplate, PromptConfig) tuple for the given node.
        
        Args:
            node_name: Name of the pipeline node (matches directory name in templates/)
            variant: Prompt variant — "default" uses user.md, others use {variant}_user.md
            
        Returns:
            Tuple of (compiled ChatPromptTemplate, PromptConfig with inference params)
            
        Raises:
            FileNotFoundError: If the prompt template directory or required files don't exist
        """
        cache_key = f"{node_name}:{variant}"
        
        if cache_key not in self._cache:
            self._cache[cache_key] = self._load(node_name, variant)
            logger.info("Loaded prompt: %s (variant=%s, version=%s)", 
                       node_name, variant, self._cache[cache_key][1].version)
        
        return self._cache[cache_key]

    def _load(self, node_name: str, variant: str) -> tuple[ChatPromptTemplate, PromptConfig]:
        """Load prompt files from disk and assemble into a ChatPromptTemplate."""
        base_dir = self._templates_dir / node_name

        if not base_dir.exists():
            raise FileNotFoundError(f"Prompt template directory not found: {base_dir}")

        # Load config
        config_path = base_dir / "config.yaml"
        with open(config_path, "r", encoding="utf-8") as f:
            raw_config = yaml.safe_load(f)

        config = PromptConfig(
            name=raw_config["name"],
            version=raw_config["version"],
            model_target=raw_config["model_target"],
            temperature=raw_config["temperature"],
            max_tokens=raw_config["max_tokens"],
            output_schema=raw_config.get("output_schema"),
            description=raw_config.get("description", ""),
        )

        # Load system message
        system_path = base_dir / "system.md"
        system_content = system_path.read_text(encoding="utf-8").strip()

        # Load user message (variant-aware)
        if variant == "default":
            user_path = base_dir / "user.md"
        else:
            user_path = base_dir / f"{variant}_user.md"

        if not user_path.exists():
            raise FileNotFoundError(f"User template not found: {user_path}")

        user_content = user_path.read_text(encoding="utf-8").strip()

        # Assemble messages
        messages: list[tuple[str, str]] = [("system", system_content)]

        # Load few-shot examples if they exist
        examples_path = base_dir / "examples.json"
        if examples_path.exists():
            examples = json.loads(examples_path.read_text(encoding="utf-8"))
            for example in examples:
                messages.append(("human", example["input"]))
                messages.append(("ai", example["output"]))

        messages.append(("human", user_content))

        template = ChatPromptTemplate.from_messages(messages)
        return template, config

    def reload(self, node_name: Optional[str] = None) -> None:
        """
        Clear cache to force reload from disk.
        
        Args:
            node_name: If provided, only reload this node's prompts. 
                      If None, clear entire cache.
        """
        if node_name:
            keys_to_remove = [k for k in self._cache if k.startswith(f"{node_name}:")]
            for key in keys_to_remove:
                del self._cache[key]
            logger.info("Reloaded prompts for node: %s", node_name)
        else:
            self._cache.clear()
            logger.info("Reloaded all prompts")

    def list_available(self) -> list[dict]:
        """List all available prompt templates with their configs."""
        available = []
        for dir_path in sorted(self._templates_dir.iterdir()):
            if dir_path.is_dir() and (dir_path / "config.yaml").exists():
                config_path = dir_path / "config.yaml"
                with open(config_path, "r", encoding="utf-8") as f:
                    raw = yaml.safe_load(f)
                available.append({
                    "name": raw["name"],
                    "version": raw["version"],
                    "model_target": raw["model_target"],
                    "description": raw.get("description", ""),
                })
        return available