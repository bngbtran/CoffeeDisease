"""Runtime settings (environment variables / .env)."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    vision_grpc_addr: str = ""  # empty -> run the ONNX model in-process
    vision_model_dir: str = "models/vision"
    vision_model_url: str = ""  # base URL holding model.onnx + model_meta.json, downloaded if missing
    vision_timeout: float = 5.0
    detector_model_dir: str = "models/segmenter"  # optional leaf segmenter (multi-leaf photos)
    detector_model_url: str = ""  # base URL holding leaf_detector.int8.onnx + leaf_detector.json
    database_url: str = "sqlite:///data/coffeedoc.db"
    kb_dir: str = "knowledge_base/docs"
    pesticides_csv: str = "knowledge_base/pesticides.csv"
    prompts_path: str = "configs/prompts/advisory_v1.yaml"
    max_upload_mb: float = 10.0
    rate_limit_per_minute: int = 30
    admin_token: str = ""  # set to protect GET /stats
    store_images: bool = False  # privacy: uploaded images are not stored by default


@lru_cache
def get_settings() -> Settings:
    return Settings()
