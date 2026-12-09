"""Etiquetas de triple barrera alineadas con el protocolo de riesgo.

Para una entrada en la apertura de la vela i+1 (señal al cierre de i) con
SL = sl_mult x ATR(i) y TP = rr x SL, la etiqueta es 1 si el TP se toca antes
que el SL dentro de ``horizon`` velas; 0 si se toca antes el SL, o si vence el
plazo sin tocar ninguno. Igual que el motor: si una vela toca ambos, cuenta el
SL (supuesto conservador). ``end_idx`` guarda la vela en que se resuelve la
etiqueta, necesario para purgar la validación cruzada.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def triple_barrier(frame: pd.DataFrame, side: pd.Series, sl_mult: float = 2.0, rr: float = 2.0,
                   horizon: int = 30) -> pd.DataFrame:
    o, h, l = (frame[k].to_numpy(float) for k in ("open", "high", "low"))
    atr = frame["atr14"].to_numpy(float)
    s_arr = side.reindex(frame.index).fillna(0).to_numpy(int)
    n = len(frame)
    label = np.full(n, np.nan)
    end_idx = np.full(n, -1, dtype=int)
    ret_r = np.full(n, np.nan)
    for i in range(n - 1):
        s = s_arr[i]
        if s == 0 or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        entry = o[i + 1]
        dist = sl_mult * atr[i]
        sl, tp = entry - s * dist, entry + s * dist * rr
        last = min(n - 1, i + horizon)
        res, j_end = 0.0, last
        r = np.nan
        for j in range(i + 1, last + 1):
            hit_sl = l[j] <= sl if s > 0 else h[j] >= sl
            hit_tp = h[j] >= tp if s > 0 else l[j] <= tp
            if hit_sl:
                res, j_end, r = 0.0, j, -1.0
                break
            if hit_tp:
                res, j_end, r = 1.0, j, rr
                break
        else:
            if i + horizon > n - 1:      # sin futuro suficiente: sin etiqueta
                continue
            r = s * (frame["close"].iat[last] - entry) / dist
        label[i], end_idx[i], ret_r[i] = res, j_end, r
    return pd.DataFrame({"label": label, "end_idx": end_idx, "ret_r": ret_r}, index=frame.index)
