"""Configuration loader for OAra Gym (single-machine default)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("~/.config/oara-gym/gym.yaml")


@dataclass(frozen=True)
class ServiceConfig:
    host: str = "127.0.0.1"
    port: int = 18097
    token_env: str = "OARA_GYM_READ_TOKEN"

    def expected_token(self) -> str:
        return os.environ.get(self.token_env, "").strip()


@dataclass(frozen=True)
class ControlServiceConfig:
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 18098
    token_env: str = "OARA_GYM_CONTROL_TOKEN"
    intent_ttl_s: int = 120
    min_interval_s: int = 600
    max_per_day: int = 6

    def expected_token(self) -> str:
        return os.environ.get(self.token_env, "").strip()


@dataclass(frozen=True)
class GymConfig:
    prometheus_url: str = "http://127.0.0.1:8005"
    prometheus_token_env: str = "PROMETHEUS_API_TOKEN"
    work_dir: Path = field(default_factory=lambda: Path("~/.local/share/oara-gym").expanduser())
    runs_dir: Path = field(default_factory=lambda: Path("~/.local/share/oara-gym/runs").expanduser())
    models_dir: Path = field(default_factory=lambda: Path("~/.local/share/oara-gym/models").expanduser())
    control_dir: Path = field(default_factory=lambda: Path("~/.local/share/oara-gym/control").expanduser())
    recipes_dir: Path = field(default_factory=lambda: Path("~/.config/oara-gym/recipes").expanduser())
    status_service: ServiceConfig = field(default_factory=ServiceConfig)
    control_service: ControlServiceConfig = field(default_factory=ControlServiceConfig)


def _expand(val: str | Path) -> Path:
    return Path(str(val)).expanduser()


def load_config(path: Path | None = None) -> GymConfig:
    cfg_path = (path or DEFAULT_CONFIG_PATH).expanduser()
    raw: dict[str, Any] = {}
    if cfg_path.is_file():
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded

    prom = raw.get("prometheus") or {}
    paths = raw.get("paths") or {}
    work = _expand(paths.get("work_dir", "~/.local/share/oara-gym"))
    runs = _expand(paths.get("runs_dir", work / "runs"))
    models = _expand(paths.get("models_dir", work / "models"))
    ctrl_dir = _expand(paths.get("control_dir", work / "control"))
    recipes = _expand(paths.get("recipes_dir", "~/.config/oara-gym/recipes"))

    st = raw.get("status_service") or {}
    ct = raw.get("control_service") or {}

    return GymConfig(
        prometheus_url=str(prom.get("url", "http://127.0.0.1:8005")).rstrip("/"),
        prometheus_token_env=str(prom.get("token_env", "PROMETHEUS_API_TOKEN")),
        work_dir=work,
        runs_dir=runs,
        models_dir=models,
        control_dir=ctrl_dir,
        recipes_dir=recipes,
        status_service=ServiceConfig(
            host=str(st.get("host", "127.0.0.1")),
            port=int(st.get("port", 18097)),
            token_env=str(st.get("token_env", "OARA_GYM_READ_TOKEN")),
        ),
        control_service=ControlServiceConfig(
            enabled=bool(ct.get("enabled", False)),
            host=str(ct.get("host", "127.0.0.1")),
            port=int(ct.get("port", 18098)),
            token_env=str(ct.get("token_env", "OARA_GYM_CONTROL_TOKEN")),
            intent_ttl_s=int(ct.get("intent_ttl_s", 120)),
            min_interval_s=int(ct.get("min_interval_s", 600)),
            max_per_day=int(ct.get("max_per_day", 6)),
        ),
    )
