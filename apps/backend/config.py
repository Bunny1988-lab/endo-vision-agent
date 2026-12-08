"""Centralized configuration and structured logging for EndoVision AI."""

from functools import lru_cache
import json
import logging
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")


class Settings(BaseModel):
    """Application settings loaded from environment variables."""

    app_name: str = "EndoVision AI"
    app_version: str = "0.1.0"
    env: Literal["development", "staging", "production", "test"] = Field(
        default=os.getenv("ENDOVISION_ENV", "development")
    )
    log_level: str = Field(default=os.getenv("ENDOVISION_LOG_LEVEL", "INFO"))
    api_host: str = Field(default=os.getenv("ENDOVISION_API_HOST", "127.0.0.1"))
    api_port: int = Field(default=int(os.getenv("ENDOVISION_API_PORT", "8000")))
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv(
                "ENDOVISION_CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173",
            ).split(",")
            if origin.strip()
        ]
    )


class JsonFormatter(logging.Formatter):
    """Compact structured JSON log formatter."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger with structured JSON output."""
    root = logging.getLogger()
    root.setLevel(level.upper())
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
