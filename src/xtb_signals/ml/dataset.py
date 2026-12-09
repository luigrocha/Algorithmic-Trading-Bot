"""Candidatos y features para el filtro de ML.

Candidatos: cada vela donde la tendencia (EMA50 frente a EMA200, confirmada por
la temporalidad superior) marca un lado. Son muchos más que las señales del
baseline, lo que da muestra para entrenar; el modelo decide cuáles tomar.
Las features son adimensionales (distancias en ATR, osciladores, ratios) para
que sirvan a lo largo de 10 años de precios muy distintos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ML_FEATURES = [
    "side", "d_ema20", "d_ema50", "d_ema200", "ema20_50", "ema50_200", "ema_align",
    "rsi14", "rsi14_chg", "macd_hist_atr", "macd_atr", "bb_pctb", "bb_width", "atr_pct", "atr_z",
    "rel_volume", "ret_1", "ret_5", "ret_20", "range_pos_20", "htf_d_ema50", "htf_ema_align", "htf_rsi14",
    "baseline_signal", "dow", "hour",
]


def candidate_sides(f: pd.DataFrame) -> pd.Series:
    up = (f["ema50"] > f["ema200"]) & (f["htf_ema50"] > f["htf_ema200"])
    down = (f["ema50"] < f["ema200"]) & (f["htf_ema50"] < f["htf_ema200"])
    side = pd.Series(0, index=f.index, dtype=int)
    side[up.fillna(False)] = 1
    side[down.fillna(False)] = -1
    side[f["atr14"].isna() | f["ema200"].isna() | f["htf_ema200"].isna()] = 0
    return side


def ml_features(f: pd.DataFrame, side: pd.Series, baseline_side: pd.Series | None = None) -> pd.DataFrame:
    a = f["atr14"].replace(0, np.nan)
    c = f["close"]
    s = side.astype(float)
    x = pd.DataFrame(index=f.index)
    x["side"] = s
    # distancias orientadas al lado del candidato (positivo = a favor)
    x["d_ema20"] = s * (c - f["ema20"]) / a
    x["d_ema50"] = s * (c - f["ema50"]) / a
    x["d_ema200"] = s * (c - f["ema200"]) / a
    x["ema20_50"] = s * (f["ema20"] - f["ema50"]) / a
    x["ema50_200"] = s * (f["ema50"] - f["ema200"]) / a
    x["ema_align"] = s * f["ema_align"]
    rsi = f["rsi14"]
    x["rsi14"] = np.where(s >= 0, rsi, 100 - rsi)
    x["rsi14_chg"] = s * rsi.diff(3)
    x["macd_hist_atr"] = s * f["macd_hist"] / a
    x["macd_atr"] = s * f["macd"] / a
    x["bb_pctb"] = np.where(s >= 0, f["bb_pctb"], 1 - f["bb_pctb"])
    x["bb_width"] = f["bb_width"]
    x["atr_pct"] = f["atr_pct"]
    x["atr_z"] = f["atr_z"]
    x["rel_volume"] = f["rel_volume"]
    for k in (1, 5, 20):
        x[f"ret_{k}"] = s * (c / c.shift(k) - 1) / f["atr_pct"].replace(0, np.nan)
    hi, lo = f["high"].rolling(20).max(), f["low"].rolling(20).min()
    pos = (c - lo) / (hi - lo).replace(0, np.nan)
    x["range_pos_20"] = np.where(s >= 0, pos, 1 - pos)
    x["htf_d_ema50"] = s * (f["htf_close"] - f["htf_ema50"]) / a
    x["htf_ema_align"] = s * f["htf_ema_align"]
    htf_rsi = f["htf_rsi14"] if "htf_rsi14" in f else pd.Series(np.nan, index=f.index)
    x["htf_rsi14"] = np.where(s >= 0, htf_rsi, 100 - htf_rsi)
    bs = baseline_side.reindex(f.index).fillna(0) if baseline_side is not None else pd.Series(0, index=f.index)
    x["baseline_signal"] = (bs * s > 0).astype(float)
    local = f.index.tz_convert("America/New_York")
    x["dow"] = local.dayofweek
    x["hour"] = local.hour
    return x[ML_FEATURES].replace([np.inf, -np.inf], np.nan)
