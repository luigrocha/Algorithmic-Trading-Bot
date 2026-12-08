"""Validaciones de calidad sobre velas antes de guardarlas o usarlas."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .resample import NY, regular_session


@dataclass
class QualityReport:
    rows: int
    duplicates: int = 0
    not_sorted: bool = False
    invalid_ohlc: int = 0
    non_positive: int = 0
    negative_volume: int = 0
    session_gaps: int = 0
    price_jumps: int = 0
    issues: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


def check_bars(df: pd.DataFrame, freq: str = "15min", jump_mult: float = 5.0, max_gap_ratio: float = 0.02) -> QualityReport:
    r = QualityReport(rows=len(df))
    if df.empty:
        r.issues.append("Sin datos")
        return r
    r.duplicates = int(df.index.duplicated().sum())
    r.not_sorted = not df.index.is_monotonic_increasing
    r.invalid_ohlc = int(((df["high"] < df[["open", "close", "low"]].max(axis=1)) |
                          (df["low"] > df[["open", "close", "high"]].min(axis=1))).sum())
    r.non_positive = int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum())
    r.negative_volume = int((df["volume"] < 0).sum())

    # huecos dentro de la sesión regular: velas esperadas que faltan en días con datos
    sess = regular_session(df)
    if not sess.empty:
        local = sess.index.tz_convert(NY)
        per_day = pd.Series(1, index=local).groupby(local.date).count()
        expected = pd.Timedelta("6h30min") // pd.Timedelta(freq)
        r.session_gaps = int((expected - per_day).clip(lower=0).sum())

    # saltos: cambio de cierre mayor que jump_mult x rango medio de 100 velas
    rng = (df["high"] - df["low"]).rolling(100, min_periods=20).mean()
    r.price_jumps = int((df["close"].diff().abs() > jump_mult * rng).sum())

    if r.duplicates:
        r.issues.append(f"{r.duplicates} velas duplicadas")
    if r.not_sorted:
        r.issues.append("Índice no ordenado")
    if r.invalid_ohlc:
        r.issues.append(f"{r.invalid_ohlc} velas con OHLC incoherente")
    if r.non_positive:
        r.issues.append(f"{r.non_positive} velas con precio <= 0")
    if r.negative_volume:
        r.issues.append(f"{r.negative_volume} velas con volumen negativo")
    if sess.size and r.session_gaps > max_gap_ratio * len(sess):
        r.issues.append(f"{r.session_gaps} velas de sesión faltantes (> {max_gap_ratio:.0%})")
    if r.price_jumps:
        r.issues.append(f"{r.price_jumps} saltos de precio > {jump_mult:g}x rango medio (revisar splits o errores)")
    return r
