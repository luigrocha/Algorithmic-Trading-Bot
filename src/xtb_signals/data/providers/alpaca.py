"""Velas históricas de la Market Data API de Alpaca.

El plan gratuito (Basic) da histórico desde 2016 con 200 llamadas/min; los
últimos 15 minutos no están disponibles en el plan gratuito. Credenciales en
ALPACA_API_KEY_ID y ALPACA_API_SECRET_KEY.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone

import pandas as pd
import requests

from .base import BAR_COLUMNS, DataProvider, empty_bars

TIMEFRAMES = {"15m": "15Min", "1h": "1Hour", "4h": "4Hour", "1d": "1Day"}


class AlpacaProvider(DataProvider):
    name = "alpaca"
    BASE = "https://data.alpaca.markets/v2/stocks/{symbol}/bars"

    def __init__(self, key_id: str | None = None, secret: str | None = None, feed: str = "sip",
                 session=None, max_retries: int = 5, sleep=time.sleep):
        self.key_id = key_id or os.environ.get("ALPACA_API_KEY_ID")
        self.secret = secret or os.environ.get("ALPACA_API_SECRET_KEY")
        if not self.key_id or not self.secret:
            raise ValueError("Faltan ALPACA_API_KEY_ID o ALPACA_API_SECRET_KEY")
        self.feed = feed
        self.session = session or requests.Session()
        self.max_retries = max_retries
        self.sleep = sleep

    def _get(self, url: str, params: dict) -> dict:
        headers = {"APCA-API-KEY-ID": self.key_id, "APCA-API-SECRET-KEY": self.secret}
        for attempt in range(self.max_retries):
            resp = self.session.get(url, params=params, headers=headers, timeout=30)
            if resp.status_code == 429 or resp.status_code >= 500:
                self.sleep(min(60, 2 ** attempt))
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"Alpaca no respondió tras {self.max_retries} intentos ({resp.status_code})")

    def fetch_bars(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> pd.DataFrame:
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"Timeframe no soportado: {timeframe}")
        params = {
            "timeframe": TIMEFRAMES[timeframe],
            "start": _rfc3339(start),
            "end": _rfc3339(end),
            "limit": 10000,
            "adjustment": "all",
            "feed": self.feed,
        }
        rows: list[dict] = []
        url = self.BASE.format(symbol=symbol)
        while True:
            data = self._get(url, params)
            rows.extend(data.get("bars") or [])
            token = data.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
        if not rows:
            return empty_bars()
        df = pd.DataFrame(rows).rename(columns={"t": "ts", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df.set_index("ts")[BAR_COLUMNS].astype("float64").sort_index()
        return df[~df.index.duplicated(keep="last")]


def _rfc3339(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
