"""Settings, read from environment variables or a local .env file."""

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CTIE_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    data_dir: Path = Path("data")
    ontology_path: Path = Path("ontology/ctie.ttl")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    api_base_url: str = "https://clinicaltrials.gov/api/v2"
    request_interval_seconds: float = Field(default=1.0, ge=0)
    request_timeout_seconds: float = Field(default=60.0, gt=0)
    request_max_attempts: int = Field(default=5, ge=1)

    studies_per_bucket: int = Field(default=260, ge=1)
    max_reject_rate: float = Field(default=0.02, ge=0, le=1)

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # For example ["DmlExecutionProvider"] to use a GPU. Needs a matching onnxruntime build.
    embedding_providers: list[str] | None = None
    embedding_batch_size: int = Field(default=32, ge=1)

    # Read from GOOGLE_API_KEY, the name Google's own tools use. SecretStr hides it in logs.
    google_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GOOGLE_API_KEY", "GEMINI_API_KEY")
    )
    llm_model: str = "gemini-3.5-flash-lite"
    llm_timeout_seconds: float = Field(default=20.0, gt=0)
    llm_max_attempts: int = Field(default=3, ge=1)
    # Published prices in US dollars per million tokens. Update these if you change the model.
    llm_input_price: float = Field(default=0.30, ge=0)
    llm_output_price: float = Field(default=2.50, ge=0)

    # Grades answers during evaluation. A different, stronger model is a fairer judge.
    judge_model: str = "gemini-helium"

    evidence_passages: int = Field(default=8, ge=1, le=20)
    list_size: int = Field(default=10, ge=1, le=50)

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def vectors_dir(self) -> Path:
        return self.data_dir / "vectors"

    @property
    def graph_dir(self) -> Path:
        return self.data_dir / "graph"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def rejects_dir(self) -> Path:
        return self.data_dir / "rejects"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "ctie.db"
