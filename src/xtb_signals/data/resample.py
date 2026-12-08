"""Agrega velas de 15m a 1h y 4h alineadas con la sesión de NASDAQ (09:30 ET)."""
from __future__ import annotations

import pandas as pd

from .providers.base import BAR_COLUMNS

NY = "America/New_York"
_RULES = {"1h": ("1h", "30min"), "4h": ("4h", "9h30min")}
_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def regular_session(df: pd.DataFrame) -> pd.DataFrame:
    """Filtra a la sesión regular 09:30-16:00 ET, lunes a viernes."""
    local = df.index.tz_convert(NY)
    minutes = local.hour * 60 + local.minute
    mask = (minutes >= 570) & (minutes < 960) & (local.dayofweek < 5)
    return df[mask]


def resample_bars(df: pd.DataFrame, target: str) -> pd.DataFrame:
    if target not in _RULES:
        raise ValueError(f"Destino no soportado: {target}")
    if df.empty:
        return df
    rule, offset = _RULES[target]
    local = df.tz_convert(NY)
    out = local.resample(rule, origin="start_day", offset=offset, label="left", closed="left").agg(_AGG)
    out = out.dropna(subset=["open"])
    out.index = out.index.tz_convert("UTC").rename("ts")
    return out[BAR_COLUMNS]
