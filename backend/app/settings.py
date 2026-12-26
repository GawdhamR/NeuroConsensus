# Modified for the GPL-3.0-only source distribution. See NOTICE.
from __future__ import annotations

from functools import lru_cache
from urllib.parse import quote_plus

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: str = "development"
    database_url: str = "sqlite:///./neuroconsensus.db"
    database_auto_create: bool = True
    db_host: str | None = None
    db_port: int = 5432
    db_user: str | None = None
    db_password: str | None = None
    db_name: str = "neuroconsensus"
    redis_url: str = "redis://redis:6379/0"
    storage_backend: str = "local"
    local_storage_root: str = "./var/storage"
    real_data_root: str = "./var/real-data"
    s3_bucket: str | None = None
    s3_endpoint_url: str | None = None
    aws_region: str = "us-east-1"
    oidc_issuer: str | None = None
    oidc_audience: str | None = None
    oidc_jwks_url: str | None = None
    dev_auth_bypass: bool = False
    allow_synthetic_demo: bool = True
    job_execution_mode: str = "inline"
    cors_origins: str = "http://localhost:3000,http://localhost:5173"
    artifact_signing_secret: str = Field(min_length=16)
    max_upload_bytes: int = 15 * 1024**3
    workspace_storage_quota_bytes: int = 100 * 1024**3
    max_api_body_bytes: int = 10 * 1024**2
    rate_limit_per_minute: int = 180
    malware_scan_command: str | None = None
    malware_scan_required: bool = False
    api_version: str = "v1"
    build_id: str = "dev"

    @model_validator(mode="after")
    def validate_production(self) -> "Settings":
        if not self.database_url and self.db_host and self.db_user and self.db_password:
            user = quote_plus(self.db_user)
            password = quote_plus(self.db_password)
            self.database_url = (
                f"postgresql+psycopg://{user}:{password}@{self.db_host}:{self.db_port}/{self.db_name}"
            )
        if self.environment == "production":
            if self.database_auto_create:
                raise ValueError("DATABASE_AUTO_CREATE must be false in production; run Alembic migrations")
            if not self.database_url or self.database_url.startswith("sqlite"):
                raise ValueError("a PostgreSQL database connection is required in production")
            if self.dev_auth_bypass:
                raise ValueError("DEV_AUTH_BYPASS must be false in production")
            if self.allow_synthetic_demo:
                raise ValueError("ALLOW_SYNTHETIC_DEMO must be false in production")
            if not self.oidc_issuer or not self.oidc_audience:
                raise ValueError("OIDC issuer and audience are required in production")
            if self.artifact_signing_secret.startswith("development-"):
                raise ValueError("production artifact signing secret is not configured")
            if self.malware_scan_required and not self.malware_scan_command:
                raise ValueError("MALWARE_SCAN_COMMAND is required when malware scanning is mandatory")
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return [x.strip() for x in self.cors_origins.split(",") if x.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
