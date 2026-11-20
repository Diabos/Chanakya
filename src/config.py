"""
CHANAKYA Configuration System

Loads configuration from environment variables and .env file.
All secrets remain in environment variables — never logged.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv


def _find_project_root() -> Path:
    """Walk up from this file to find the project root (contains .env or src/)."""
    current = Path(__file__).resolve().parent
    while current != current.parent:
        if (current / ".env").exists() or (current / "src").exists():
            return current
        current = current.parent
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = _find_project_root()
load_dotenv(PROJECT_ROOT / ".env")


@dataclass
class OllamaConfig:
    base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model: str = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    timeout: int = int(os.getenv("OLLAMA_TIMEOUT", "120"))
    temperature: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.7"))
    max_tokens: int = int(os.getenv("OLLAMA_MAX_TOKENS", "2048"))


@dataclass
class ForecastConfig:
    model_path: str = os.getenv(
        "CHANAKYA_MODEL_PATH",
        str(PROJECT_ROOT / "models" / "chanakya_dcf.pt"),
    )
    data_path: str = os.getenv(
        "CHANAKYA_DATA_PATH",
        str(PROJECT_ROOT / "data"),
    )
    top_k: int = int(os.getenv("TOP_K", "5"))
    confidence_threshold: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.15"))
    temperature: float = float(os.getenv("FORECAST_TEMPERATURE", "1.0"))


@dataclass
class KnowledgeConfig:
    attack_catalog_path: str = os.getenv(
        "ATTACK_CATALOG_PATH",
        str(PROJECT_ROOT / "knowledge" / "attack_catalog.json"),
    )
    # D3FEND alignment is carried inside each defense entry (`d3fend_id`,
    # `d3fend_name`) rather than in a separate catalog file. There is no
    # `knowledge/d3fend_catalog.json`; a path option for one would only ever
    # have been ignored.
    defense_catalog_path: str = os.getenv(
        "DEFENSE_CATALOG_PATH",
        str(PROJECT_ROOT / "knowledge" / "defense_catalog.json"),
    )


@dataclass
class ConversationConfig:
    max_context_messages: int = int(os.getenv("MAX_CONTEXT_MESSAGES", "50"))
    max_input_length: int = int(os.getenv("MAX_INPUT_LENGTH", "4096"))


@dataclass
class LoggingConfig:
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_file: str = os.getenv(
        "LOG_FILE", str(PROJECT_ROOT / "logs" / "chanakya.log")
    )
    audit_log_file: str = os.getenv(
        "AUDIT_LOG_FILE", str(PROJECT_ROOT / "logs" / "audit.log")
    )
    enable_audit: bool = os.getenv("ENABLE_AUDIT_LOG", "true").lower() == "true"


@dataclass
class ChanakyaConfig:
    """Top-level configuration container."""
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    knowledge: KnowledgeConfig = field(default_factory=KnowledgeConfig)
    conversation: ConversationConfig = field(default_factory=ConversationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    project_root: Path = PROJECT_ROOT


def get_config() -> ChanakyaConfig:
    """Return a fresh configuration instance."""
    return ChanakyaConfig()
