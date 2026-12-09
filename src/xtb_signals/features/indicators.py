"""Indicadores obligatorios del proyecto, en pandas puro.

Todos son causales: el valor de la vela i solo usa velas <= i. Las features de
temporalidades superiores se unen por hora de CIERRE para no filtrar futuro.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ema20", "ema50", "ema200", "ema_align",
    "rsi14", "macd", "macd_signal", "macd_hist",
    "bb_mid", "bb_upper", "bb_lower", "bb_pctb", "bb_width",
    "atr14", "atr_pct", "atr_z",
    "rel_volume",
]


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0).where(gain.notna())


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Añade las features obligatorias a un DataFrame OHLCV."""
    out = df.copy()
    c = out["close"]
    out["ema20"], out["ema50"], out["ema200"] = ema(c, 20), ema(c, 50), ema(c, 200)
    # +1 alineación alcista completa, -1 bajista, 0 mixta
    up = (out["ema20"] > out["ema50"]) & (out["ema50"] > out["ema200"])
    down = (out["ema20"] < out["ema50"]) & (out["ema50"] < out["ema200"])
    out["ema_align"] = np.select([up, down], [1, -1], 0).astype(float)
    out.loc[out["ema200"].isna(), "ema_align"] = np.nan

    out["rsi14"] = rsi(c, 14)
    fast, slow = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    out["macd"] = (fast - slow).where(c.expanding().count() >= 26)
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    mid = c.rolling(20).mean()
    std = c.rolling(20).std(ddof=0)
    out["bb_mid"], out["bb_upper"], out["bb_lower"] = mid, mid + 2 * std, mid - 2 * std
    width = out["bb_upper"] - out["bb_lower"]
    out["bb_pctb"] = (c - out["bb_lower"]) / width.replace(0, np.nan)
    out["bb_width"] = width / mid

    out["atr14"] = atr(out, 14)
    out["atr_pct"] = out["atr14"] / c
    roll = out["atr14"].rolling(100, min_periods=50)
    out["atr_z"] = (out["atr14"] - roll.mean()) / roll.std(ddof=0).replace(0, np.nan)

    # volumen relativo frente a la media de las 20 velas ANTERIORES
    out["rel_volume"] = out["volume"] / out["volume"].rolling(20).mean().shift(1)
    return out


def add_higher_timeframe(base: pd.DataFrame, base_tf: str, higher: pd.DataFrame, higher_tf: str,
                         prefix: str = "htf_", session_tz: str = "America/New_York",
                         session_close: str = "16h", columns=("close", "ema20", "ema50", "ema200", "ema_align", "rsi14", "macd_hist")) -> pd.DataFrame:
    """Une features de una temporalidad superior sin look-ahead.

    Una vela de ``base`` que cierra en t solo ve velas de ``higher`` que hayan
    cerrado en <= t. Las velas de 4h de la sesión no duran siempre 4h (la última
    cierra a las 16:00 ET), así que el cierre se toma como el inicio de la
    siguiente vela o inicio + duración, lo que llegue antes.
    """
    hb = higher[list(columns)].copy()
    nominal = pd.Series(hb.index + pd.Timedelta(higher_tf), index=hb.index)
    local = hb.index.tz_convert(session_tz)
    session_end = pd.Series(
        (local.normalize() + pd.Timedelta(session_close)).tz_convert("UTC"), index=hb.index)
    # una vela de sesión no cierra después del cierre de la sesión de su día
    in_session = hb.index < session_end
    close_time = nominal.where(~in_session | (nominal <= session_end), session_end)
    hb = hb.add_prefix(prefix)
    hb["_close"] = close_time
    left = base.copy()
    left["_close"] = left.index + pd.Timedelta(base_tf)
    merged = pd.merge_asof(left.reset_index().sort_values("_close"), hb.sort_values("_close"),
                           on="_close", direction="backward")
    merged = merged.set_index(base.index.name or "ts").drop(columns="_close")
    merged.index.name = base.index.name
    return merged
