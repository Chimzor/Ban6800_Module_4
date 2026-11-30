"""Configuration and path handling for the Module 4 validation pack."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "model_config.yaml"


@dataclass(frozen=True)
class Settings:
    raw: dict[str, Any]
    root: Path = ROOT

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def data_path(self) -> Path:
        return self.root / self.raw["data"]["gold_path"]

    @property
    def raw_data_path(self) -> Path:
        return self.root / self.raw["data"]["raw_path"]

    @property
    def target(self) -> str:
        return str(self.raw["target"]["executed_target"])

    @property
    def categorical(self) -> list[str]:
        return list(self.raw["features"]["categorical"])

    @property
    def numeric(self) -> list[str]:
        return list(self.raw["features"]["numeric"])

    @property
    def features(self) -> list[str]:
        return self.categorical + self.numeric

    @property
    def protected(self) -> list[str]:
        return list(self.raw["fairness"]["protected_attributes"])

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)


def load_settings(path: Path | None = None) -> Settings:
    config_path = path or CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as handle:
        return Settings(raw=yaml.safe_load(handle))
