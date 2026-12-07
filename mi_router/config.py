from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def default_home() -> Path:
    override = os.environ.get("MI_ROUTER_HOME")
    return Path(override).expanduser() if override else Path.home() / ".mi-router"


@dataclass
class Settings:
    home: Path
    db_path: Path
    host: str = "127.0.0.1"
    port: int = 8787
    api_key: str | None = None          # gateway auth ("mi-router-local" by convention)
    request_timeout: float = 120.0
    max_attempts: int = 3
    breaker_threshold: int = 3
    breaker_cooldown: float = 60.0
    min_confidence_gateway: float = 0.0  # reserved for adaptive routing
    secrets_path: Path | None = None
    allow_origin: str | None = None

    def __post_init__(self) -> None:
        self.home = Path(self.home)
        self.db_path = Path(self.db_path)
        if self.secrets_path is None:
            self.secrets_path = self.home / "secrets.json"

    @classmethod
    def from_env(cls) -> "Settings":
        home = default_home()
        db = os.environ.get("MI_ROUTER_DB")
        return cls(
            home=home,
            db_path=Path(db) if db else home / "router.db",
            host=os.environ.get("MI_ROUTER_HOST", "127.0.0.1"),
            port=int(os.environ.get("MI_ROUTER_PORT", "8787")),
            api_key=os.environ.get("MI_ROUTER_API_KEY") or None,
            request_timeout=float(os.environ.get("MI_ROUTER_TIMEOUT", "120")),
            max_attempts=int(os.environ.get("MI_ROUTER_MAX_ATTEMPTS", "3")),
            breaker_threshold=int(os.environ.get("MI_ROUTER_BREAKER_THRESHOLD", "3")),
            breaker_cooldown=float(os.environ.get("MI_ROUTER_BREAKER_COOLDOWN", "60")),
            allow_origin=os.environ.get("MI_ROUTER_ALLOW_ORIGIN") or None,
        )


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings.from_env()
    return _settings
