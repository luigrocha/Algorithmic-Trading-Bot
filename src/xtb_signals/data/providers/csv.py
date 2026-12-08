"""Proveedor desde CSV local (exportaciones, pruebas). Columnas: ts,open,high,low,close,volume."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from .base import BAR_COLUMNS, DataProvider


class CsvProvider(DataProvider):
    name = "csv"

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def fetch_bars(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> pd.DataFrame:
        df = pd.read_csv(self.root / f"{symbol}_{timeframe}.csv")
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df.set_index("ts")[BAR_COLUMNS].astype("float64").sort_index()
        return df.loc[pd.Timestamp(start, tz="UTC") if pd.Timestamp(start).tzinfo is None else start:
                      pd.Timestamp(end, tz="UTC") if pd.Timestamp(end).tzinfo is None else end]
