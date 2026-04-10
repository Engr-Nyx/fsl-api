from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"
    cors_origins: List[str] = ["http://localhost:3000", "http://localhost:5173"]

    # Model
    model_weights_path: Path = Path("models/weights/fsl_transformer_v1.pt")
    vocabulary_path: Path = Path("models/weights/vocabulary.json")
    model_device: str = "cpu"

    # Sliding window
    window_size: int = 30
    stride: int = 10
    min_confidence: float = 0.60
    pause_gap_ms: int = 800

    # Upload
    max_video_size_mb: int = 100
    temp_upload_dir: Path = Path("/tmp/fsl_uploads")

    # Optional LLM rewrite
    enable_llm_rewrite: bool = False
    llm_api_key: str = ""
    llm_model: str = "claude-haiku-4-5-20251001"

    @property
    def max_video_size_bytes(self) -> int:
        return self.max_video_size_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
