"""Overlay de timing: una posición base fija más un tramo táctico que entra y sale.

En vez de operaciones cortas con CFD (el markup de 0,6 % ida y vuelta se come la
ventaja), se mantiene una posición base en acciones y solo se ajusta el tamaño:

    peso = base + táctico x señal,   señal ∈ {0, 1}

Señal por defecto (fijada de antemano, sin optimizar): tendencia diaria, es
decir cierre > EMA200 y EMA50 > EMA200, con los indicadores del proyecto.
La señal se calcula al cierre del día t y se ejecuta en la APERTURA de t+1.
Costes por unidad de rotación (cambio de peso) y, si se modela un CFD, swap
diario sobre el nocional y markup en cada cambio.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.resample import regular_session
from ..features.indicators import ema, rsi

NY = "America/New_York"
_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


@dataclass(frozen=True)
class OverlayParams:
    base: float = 0.5                 # fracción del capital siempre invertida
    tactical: float = 0.5             # fracción adicional cuando la señal está activa
    cost_per_turnover: float = 0.0    # coste por unidad de peso cambiada (0,005 = 0,5 % por lado)
    swap_long_pct_night: float = 0.0  # solo para CFD: coste por noche natural sobre el nocional


def daily_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Velas diarias de la sesión regular (índice = fecha de NY)."""
    s = regular_session(bars)
    local = s.tz_convert(NY)
    d = local.groupby(local.index.normalize()).agg(_AGG).dropna(subset=["open"])
    d.index = d.index.tz_localize(None).rename("date")
    return d


def trend_weights(daily: pd.DataFrame, p: OverlayParams = OverlayParams()) -> pd.Series:
    c = daily["close"]
    e50, e200 = ema(c, 50), ema(c, 200)
    on = ((c > e200) & (e50 > e200)).astype(float)
    on[e200.isna()] = 0.0
    return (p.base + p.tactical * on).rename("weight")


def run_overlay(daily: pd.DataFrame, weights: pd.Series, p: OverlayParams = OverlayParams()) -> pd.DataFrame:
    """Simula el overlay. ``weights`` se decide al cierre de t y se ejecuta en la apertura de t+1."""
    o, c = daily["open"], daily["close"]
    target = weights.reindex(daily.index).ffill().fillna(0.0)
    held = target.shift(1).fillna(0.0)          # peso vigente durante el día t (decidido el día t-1)
    prev_held = held.shift(1).fillna(0.0)
    gap = o / c.shift(1) - 1                    # cierre t-1 -> apertura t: se mantiene el peso anterior
    intraday = c / o - 1                        # apertura t -> cierre t: nuevo peso
    gross = (1 + prev_held * gap.fillna(0)) * (1 + held * intraday) - 1
    turnover = (held - prev_held).abs()
    nights = pd.Series(daily.index, index=daily.index).diff().dt.days.fillna(0)
    cost = turnover * p.cost_per_turnover + prev_held * nights * p.swap_long_pct_night
    ret = gross - cost
    return pd.DataFrame({"ret": ret, "weight": held, "turnover": turnover, "equity": (1 + ret).cumprod()})


def overlay_metrics(res: pd.DataFrame) -> dict:
    r = res["ret"]
    eq = res["equity"]
    years = max((res.index[-1] - res.index[0]).days / 365.25, 1e-9)
    cagr = float(eq.iloc[-1] ** (1 / years) - 1)
    dd = float(-(eq / eq.cummax() - 1).min())
    sharpe = float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else 0.0
    switches = int((res["turnover"] > 0).sum())
    return {"total_return": float(eq.iloc[-1] - 1), "cagr": cagr, "vol": float(r.std() * np.sqrt(252)),
            "sharpe": sharpe, "max_drawdown": dd, "calmar": cagr / dd if dd > 0 else float("inf"),
            "avg_weight": float(res["weight"].mean()), "switches_per_year": switches / years}
