"""Estrategia baseline de reglas. El ML de la fase 2 tiene que superarla neto de costes.

Dos setups, ambos filtrados por la tendencia de 4h y la volatilidad:

* Continuación de tendencia: EMAs 20>50>200 alineadas, el precio retrocede a la
  EMA20 y cierra de nuevo a favor, RSI en zona neutra-fuerte, histograma MACD a
  favor y volumen relativo que confirma.
* Reversión a la media: cierre que vuelve dentro de la banda de Bollinger tras
  perforarla, con RSI extremo, solo a favor de la tendencia de 4h.

Devuelve por vela ``side`` (+1 compra, -1 venta, 0 nada) y ``setup`` ("trend",
"reversion" o ""), calculados al CIERRE de la vela.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from ..features import add_higher_timeframe, compute_features


@dataclass(frozen=True)
class BaselineParams:
    use_trend: bool = True
    use_reversion: bool = True
    rsi_trend_low: float = 45.0
    rsi_trend_high: float = 70.0
    rsi_reversion: float = 30.0       # largo si RSI previo < 30; corto si > 70
    min_rel_volume: float = 1.0
    max_atr_z: float = 2.0            # sin entradas con volatilidad anómala

    def to_dict(self) -> dict:
        return asdict(self)


def prepare_frame(base: pd.DataFrame, base_tf: str, higher: pd.DataFrame | None, higher_tf: str = "4h") -> pd.DataFrame:
    feats = compute_features(base)
    if higher is None:
        for c in ("close", "ema50", "ema200", "ema_align"):
            feats["htf_" + c] = np.nan
        return feats
    return add_higher_timeframe(feats, base_tf, compute_features(higher), higher_tf)


def baseline_signals(f: pd.DataFrame, p: BaselineParams = BaselineParams()) -> pd.DataFrame:
    htf_up = (f["htf_close"] > f["htf_ema50"]) & (f["htf_ema50"] > f["htf_ema200"])
    htf_down = (f["htf_close"] < f["htf_ema50"]) & (f["htf_ema50"] < f["htf_ema200"])
    calm = f["atr_z"].fillna(0) <= p.max_atr_z
    vol_ok = f["rel_volume"] >= p.min_rel_volume
    false = pd.Series(False, index=f.index)

    t_long = t_short = r_long = r_short = false
    if p.use_trend:
        t_long = ((f["ema_align"] == 1) & (f["low"] <= f["ema20"]) & (f["close"] > f["ema20"])
                  & f["rsi14"].between(p.rsi_trend_low, p.rsi_trend_high) & (f["macd_hist"] > 0) & vol_ok & htf_up)
        t_short = ((f["ema_align"] == -1) & (f["high"] >= f["ema20"]) & (f["close"] < f["ema20"])
                   & f["rsi14"].between(100 - p.rsi_trend_high, 100 - p.rsi_trend_low) & (f["macd_hist"] < 0)
                   & vol_ok & htf_down)
    if p.use_reversion:
        prev_below = f["close"].shift(1) < f["bb_lower"].shift(1)
        prev_above = f["close"].shift(1) > f["bb_upper"].shift(1)
        r_long = prev_below & (f["close"] > f["bb_lower"]) & (f["rsi14"].shift(1) < p.rsi_reversion) & htf_up
        r_short = prev_above & (f["close"] < f["bb_upper"]) & (f["rsi14"].shift(1) > 100 - p.rsi_reversion) & htf_down

    long_, short = (t_long | r_long).fillna(False), (t_short | r_short).fillna(False)
    valid = calm & f["atr14"].notna() & f["ema200"].notna()
    side = pd.Series(0, index=f.index, dtype=int)
    side[long_ & ~short & valid] = 1
    side[short & ~long_ & valid] = -1
    setup = pd.Series("", index=f.index, dtype=object)
    setup[(side != 0) & (t_long | t_short).fillna(False)] = "trend"
    setup[(side != 0) & (setup == "") ] = "reversion"
    return pd.DataFrame({"side": side, "setup": setup})


def describe_signal(row: pd.Series, side: int, setup: str) -> str:
    """Motivo legible para el mensaje de la señal."""
    name = "reversión a la media" if setup == "reversion" else "continuación de tendencia"
    return (f"{name}; RSI {row['rsi14']:.0f}, MACD hist {row['macd_hist']:+.2f}, "
            f"vol. relativo {row['rel_volume']:.1f}x, tendencia 4h {'alcista' if side > 0 else 'bajista'}")
