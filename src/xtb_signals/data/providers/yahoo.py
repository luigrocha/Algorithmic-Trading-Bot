"""Velas de Yahoo Finance vía ``yfinance`` (extra ``yahoo``). Sin claves.

Límites de Yahoo: 1h solo ~730 días hacia atrás y 15m solo 60 días. Sirve para
una primera validación; no es una fuente oficial para operar en vivo.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from .base import BAR_COLUMNS, DataProvider, empty_bars

INTERVALS = {"15m": "15m", "1h": "1h", "1d": "1d"}


class YahooProvider(DataProvider):
    name = "yahoo"

    def __init__(self, download=None):
        if download is None:
            import yfinance as yf
            download = yf.download
        self._download = download

    def fetch_bars(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> pd.DataFrame:
        if timeframe not in INTERVALS:
            raise ValueError(f"Timeframe no soportado por Yahoo: {timeframe}")
        df = self._download(symbol, start=_utc(start), end=_utc(end), interval=INTERVALS[timeframe],
                            auto_adjust=True, progress=False, prepost=False, multi_level_index=False)
        if df is None or df.empty:
            return empty_bars()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower)[BAR_COLUMNS].astype("float64")
        idx = pd.DatetimeIndex(df.index)
        df.index = (idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")).rename("ts")
        df = df.dropna(subset=["open", "high", "low", "close"]).sort_index()
        return df[~df.index.duplicated(keep="last")]


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
