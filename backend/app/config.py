"""Application settings, read from environment variables (see .env.example)."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg2://denselabel:denselabel@db:5432/denselabel"
    redis_url: str = "redis://redis:6379/0"
    data_dir: Path = Path("/data")

    # How background jobs run: "rq" (Redis queue + worker containers, default),
    # "thread" (in a background thread of the API process; no Redis needed - scripts/run_local.sh)
    # or "inline" (synchronously inside the request; used by the tests).
    jobs_mode: str = "rq"
    jobs_inline: bool = False  # shortcut for jobs_mode="inline"
    # Optional: serve the built frontend from the API (used by scripts/run_local.sh).
    static_dir: Path | None = None

    # Model settings.
    # "auto": use SAM 3 when a CUDA GPU is present and the weights can be loaded.
    # "on": always try SAM 3 (also on CPU - slow). "off": never use SAM 3.
    sam3_mode: str = "auto"
    sam3_model_id: str = "facebook/sam3"
    sam2_model_id: str = "facebook/sam2.1-hiera-tiny"
    hf_token: str | None = None
    preload_models: bool = False
    # Disable all deep-learning models (manual annotation still works). Used in CI.
    disable_ml: bool = False

    # Confidence threshold for showing AI proposals, PER MODEL. Set them to the values that
    # eval/threshold_sweep.py recommends on the VALIDATION split (eval/reproduce.sh writes them to
    # results*/thresholds.env). The editor applies the value of the model in use on every image.
    threshold_sam3: float = 0.40
    threshold_project: float = 0.30
    threshold_coco: float = 0.50
    default_threshold: float = 0.4  # fallback for unknown models

    # Study mode: "Pre-label all" is blocked, so AI time is always inside the timed session.
    study_mode: bool = False
    # click mode of the SAM click tool during the study (STUDY_ONE_CLICK); locked in the editor while
    # STUDY_MODE is on, so every assisted session uses the registered setting
    study_one_click: bool = True

    max_upload_mb: int = 50
    cors_origins: str = "*"

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    for d in (s.images_dir, s.models_dir, s.exports_dir):
        d.mkdir(parents=True, exist_ok=True)
    return s
