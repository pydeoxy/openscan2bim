"""Settings, read from config/settings.yaml and overridable with OPENSCAN2BIM_* environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict, YamlConfigSettingsSource

ROOT = Path(__file__).resolve().parents[2]


class LLMSettings(BaseModel):
    host: str = "http://127.0.0.1:11434"
    model: str = "gemma4:e4b"
    alternatives: list[str] = ["qwen3.5:latest"]
    think: bool = True
    num_ctx: int = 16384
    temperature: float = 0.6
    keep_alive: str = "30m"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OPENSCAN2BIM_", env_nested_delimiter="__",
                                      yaml_file=ROOT / "config" / "settings.yaml", yaml_file_encoding="utf-8")

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, env_settings, dotenv_settings,
                                   file_secret_settings) -> tuple[PydanticBaseSettingsSource, ...]:
        # Priority: explicit arguments > OPENSCAN2BIM_* environment variables > settings.yaml > defaults
        return init_settings, env_settings, YamlConfigSettingsSource(settings_cls)

    workspace: Path = ROOT / "data" / "workspace"
    checkpoints: Path = ROOT / "checkpoints"
    default_checkpoint: str = "pointnet2_smartlab_scan_finetuned.pth"
    base_checkpoint: str = "pointnet2_s3dis_transform_seg_x3_45_checkpoint.pth"
    embedding_model: str = "dengcao/Qwen3-Embedding-0.6B:Q8_0"
    llm: LLMSettings = LLMSettings()
    host: str = "127.0.0.1"
    port: int = 8765
    viewer_max_points: int = 1_500_000


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    for name in ("workspace", "checkpoints"):  # relative paths are relative to the repo root
        p = getattr(s, name)
        if not p.is_absolute():
            setattr(s, name, (ROOT / p).resolve())
    s.workspace.mkdir(parents=True, exist_ok=True)
    return s
