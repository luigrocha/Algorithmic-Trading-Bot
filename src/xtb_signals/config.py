"""Carga de configuración desde YAML y variables de entorno."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from .models import AssetSpec, RiskConfig

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "assets.yaml"


def load_config(path: str | Path | None = None) -> tuple[dict[str, AssetSpec], RiskConfig]:
    path = Path(path or os.environ.get("XTB_SIGNALS_CONFIG", DEFAULT_CONFIG))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assets = {
        name: AssetSpec(name=name, **spec) for name, spec in raw["assets"].items()
    }
    risk = RiskConfig(**raw.get("risk", {}))
    if risk.risk_pct > risk.max_risk_pct:
        raise ValueError("risk_pct no puede superar max_risk_pct")
    if risk.max_risk_pct > 0.02:
        raise ValueError("El protocolo del proyecto limita el riesgo al 2 % por operación")
    if risk.min_reward_risk < 2.0:
        raise ValueError("El protocolo del proyecto exige R:B mínimo 1:2")
    return assets, risk


def load_costs(path: str | Path | None = None) -> dict:
    """Costes por activo para el backtest (sección ``costs`` del YAML)."""
    from .backtest.engine import CostModel

    path = Path(path or os.environ.get("XTB_SIGNALS_CONFIG", DEFAULT_CONFIG))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {name: CostModel(**c) for name, c in (raw.get("costs") or {}).items()}
