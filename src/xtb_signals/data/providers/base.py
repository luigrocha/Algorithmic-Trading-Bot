"""Contrato de los proveedores de datos históricos."""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

import pandas as pd

BAR_COLUMNS = ["open", "high", "low", "close", "volume"]


def empty_bars() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], tz="UTC", name="ts")
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in BAR_COLUMNS}, index=idx)


class DataProvider(ABC):
    """Devuelve velas con índice ``ts`` en UTC (apertura de la vela) y columnas BAR_COLUMNS,
    ajustadas por splits y dividendos."""

    name = "base"

    @abstractmethod
    def fetch_bars(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> pd.DataFrame: ...
