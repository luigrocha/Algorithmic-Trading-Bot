"""Velas sintéticas de 15m en sesión NASDAQ, para pruebas y demos sin claves de datos.

Paseo aleatorio con regímenes de tendencia y volatilidad. Los regímenes de
tendencia persisten cientos de velas, así que una estrategia tendencial puede
ganar aquí: sirven para probar el circuito, NO para validar una estrategia.
(Con los rendimientos barajados, el baseline pierde unos -0,1 R por operación
por los costes, lo que confirma que el motor no mira al futuro.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_session_bars(start: str = "2021-01-04", days: int = 500, price: float = 100.0,
                           seed: int = 0, drift: float = 0.0, vol: float = 0.0025) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = []
    for d in pd.bdate_range(start, periods=days):
        local = pd.date_range(f"{d.date()} 09:30", f"{d.date()} 15:45", freq="15min", tz="America/New_York")
        idx.append(local.tz_convert("UTC"))
    idx = pd.DatetimeIndex(np.concatenate(idx), name="ts")
    n = len(idx)
    regime_len = rng.integers(200, 1200, size=n // 200 + 2)
    regimes = np.repeat(rng.normal(drift, vol / 8, size=len(regime_len)), regime_len)[:n]
    vols = np.repeat(rng.uniform(0.6, 1.6, size=len(regime_len)), regime_len)[:n] * vol
    rets = regimes + rng.standard_normal(n) * vols
    close = price * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[price], close[:-1]])
    wick = np.abs(rng.standard_normal((2, n))) * vols * close * 0.5
    high = np.maximum(open_, close) + wick[0]
    low = np.minimum(open_, close) - wick[1]
    volume = rng.lognormal(10, 0.4, n) * (1 + 5 * np.abs(rets) / vol / 10)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
