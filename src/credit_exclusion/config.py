"""Load the YAML configs (survey codebook + pipeline params)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_params(path: str | Path = "params.yaml") -> dict[str, Any]:
    return _load(path)


@dataclass
class SurveyConfig:
    """Thin wrapper over the survey YAML so code reads `cfg.loans['outstanding']`."""

    raw: dict[str, Any]

    def __getattr__(self, item: str) -> Any:
        try:
            return self.raw[item]
        except KeyError as e:
            raise AttributeError(item) from e

    @property
    def raw_dir(self) -> Path:
        p = Path(self.raw["raw_dir"])
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def informal_codes(self) -> set[int]:
        return {int(c) for c in self.raw["non_institutional_agencies"]}

    @property
    def formal_codes(self) -> set[int]:
        return {int(c) for c in self.raw["institutional_agencies"]}


def load_survey_config(path: str | Path) -> SurveyConfig:
    return SurveyConfig(_load(path))
