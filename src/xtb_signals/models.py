"""Tipos de dominio compartidos por todo el motor."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass(frozen=True)
class AssetSpec:
    name: str
    xtb_symbol: str
    data_symbol: str
    proxy: bool
    value_per_point_per_lot: float
    min_lot: float
    lot_step: float


@dataclass(frozen=True)
class RiskConfig:
    risk_pct: float = 0.01
    max_risk_pct: float = 0.02
    sl_atr_mult: float = 2.0
    min_reward_risk: float = 2.0
    signal_valid_minutes: int = 30


@dataclass(frozen=True)
class Signal:
    """Lo que produce el modelo: una idea de entrada, aún sin dimensionar."""
    asset: str
    side: Side
    price: float          # precio de la fuente de datos (proxy si aplica)
    atr: float            # ATR(14) en las mismas unidades que price
    timeframe: str
    created_at: datetime
    probability: float | None = None
    rationale: str = ""


@dataclass(frozen=True)
class OrderTicket:
    """Orden lista para ejecutar a mano en xStation 5."""
    asset: str
    xtb_symbol: str
    side: Side
    entry: float
    stop_loss: float
    take_profit: float
    volume: float
    risk_amount: float
    risk_pct: float
    reward_risk: float
    sl_pct: float
    trailing_trigger: float   # precio al que se alcanza 1:1 y se activa el trailing
    valid_until: datetime
    timeframe: str
    probability: float | None = None
    rationale: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["side"] = self.side.value
        d["valid_until"] = self.valid_until.isoformat()
        return d
