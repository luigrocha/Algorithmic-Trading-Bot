"""Señales diarias del overlay de timing, para ejecutar a mano en xStation (acciones al contado).

Sin estado: compara el peso objetivo del último cierre con el del cierre anterior.
Si cambia, hay que actuar en la APERTURA siguiente (igual que en el backtest).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from ..features.indicators import ema
from .timing import OverlayParams, trend_weights


@dataclass
class TimingSignal:
    asset: str
    date: pd.Timestamp
    close: float
    ema50: float
    ema200: float
    weight: float
    prev_weight: float
    allocation: float
    params: OverlayParams

    @property
    def changed(self) -> bool:
        return self.weight != self.prev_weight

    @property
    def target_shares(self) -> int:
        return math.floor(self.weight * self.allocation / self.close)

    @property
    def base_shares(self) -> int:
        return math.floor(self.params.base * self.allocation / self.close)

    @property
    def tactical_shares(self) -> int:
        return math.floor(self.params.tactical * self.allocation / self.close)


def completed_sessions(daily: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Quita la sesión de hoy si el mercado aún no ha cerrado (16:00 ET + 20 min del retraso de datos)."""
    now = (now or pd.Timestamp.now(tz="UTC")).tz_convert("America/New_York")
    if len(daily) and daily.index[-1] == now.tz_localize(None).normalize() and \
            now < now.normalize() + pd.Timedelta("16h20min"):
        return daily.iloc[:-1]
    return daily


def timing_signal(daily: pd.DataFrame, asset: str, allocation: float,
                  params: OverlayParams = OverlayParams()) -> TimingSignal:
    if len(daily) < 201:
        raise ValueError(f"{asset}: hacen falta al menos 201 sesiones diarias para la EMA200 ({len(daily)})")
    w = trend_weights(daily, params)
    c = daily["close"]
    return TimingSignal(asset=asset, date=daily.index[-1], close=float(c.iloc[-1]),
                        ema50=float(ema(c, 50).iloc[-1]), ema200=float(ema(c, 200).iloc[-1]),
                        weight=float(w.iloc[-1]), prev_weight=float(w.iloc[-2]), allocation=allocation,
                        params=params)


def _usd(x: float) -> str:
    return f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def format_timing(s: TimingSignal) -> str:
    trend = s.close > s.ema200 and s.ema50 > s.ema200
    lines = []
    if s.changed:
        up = s.weight > s.prev_weight
        verb = "COMPRA" if up else "VENTA"
        lines.append(f"{verb} {s.asset} (timing diario): peso {s.prev_weight:.0%} -> {s.weight:.0%}")
        if up:
            lines.append(f"Compra unas {s.tactical_shares} acciones en la apertura (tramo táctico, "
                         f"{_usd(s.params.tactical * s.allocation)} USD).")
        else:
            lines.append("Vende en la apertura las acciones del tramo táctico que compraste con la última "
                         f"señal de subida (al precio actual equivalen a unas {s.tactical_shares}).")
        lines.append(f"Motivo: {'entra en' if trend else 'sale de'} tendencia alcista diaria "
                     "(cierre > EMA200 y EMA50 > EMA200).")
    else:
        lines.append(f"{s.asset}: sin cambios, peso {s.weight:.0%} "
                     f"({'en' if trend else 'fuera de'} tendencia alcista diaria)")
    lines.append(f"Cierre {s.date:%Y-%m-%d}: {_usd(s.close)} · EMA50 {_usd(s.ema50)} · EMA200 {_usd(s.ema200)}")
    lines.append(f"Posición objetivo: {s.target_shares} acciones (base {s.base_shares}"
                 f"{f' + táctico {s.tactical_shares}' if s.weight > s.params.base else ''}) "
                 f"sobre {_usd(s.allocation)} USD asignados")
    if s.changed:
        lines.append("Acciones al contado, no CFD. Señal informativa, no es asesoramiento financiero.")
    return "\n".join(lines)
