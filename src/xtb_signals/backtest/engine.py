"""Simulador vela a vela que aplica el protocolo de riesgo del proyecto.

Supuestos (conservadores):
* La señal se calcula al cierre de la vela i y se entra a la APERTURA de i+1,
  pagando medio spread y deslizamiento.
* SL = 2xATR(i), TP = SL x R:B. Si una vela toca SL y TP a la vez, cuenta el SL.
  Si abre con gap más allá del nivel, se sale a la apertura.
* Trailing: al tocar 1:1 el SL pasa a break-even y luego sigue a 2xATR del
  extremo favorable. Se actualiza con la vela ya cerrada, nunca dentro de ella.
* Riesgo = equity x risk_pct al entrar; unidades fraccionarias (investigación).
* Swap por cada noche (cambio de fecha en Nueva York) con la posición abierta.
* Circuit breaker: tras N pérdidas seguidas, sin entradas durante pause_hours.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..models import RiskConfig

NY = "America/New_York"


@dataclass(frozen=True)
class CostModel:
    spread_pct: float = 0.0005
    commission_pct: float = 0.0
    slippage_pct: float = 0.0001
    swap_long_pct_night: float = 0.0002
    swap_short_pct_night: float = 0.0


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series
    initial_capital: float
    params: dict = field(default_factory=dict)


def run_backtest(frame: pd.DataFrame, signals: pd.DataFrame | pd.Series, risk: RiskConfig = RiskConfig(),
                 costs: CostModel = CostModel(), capital: float = 10_000.0, risk_pct: float | None = None,
                 max_consecutive_losses: int = 3, pause_hours: float = 24.0, trailing: bool = True) -> BacktestResult:
    risk_pct = risk.risk_pct if risk_pct is None else risk_pct
    side_s = signals["side"] if isinstance(signals, pd.DataFrame) else signals
    setup_s = signals["setup"] if isinstance(signals, pd.DataFrame) and "setup" in signals else pd.Series("", index=frame.index)

    idx = frame.index
    o, h, l, c = (frame[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr = frame["atr14"].to_numpy(float)
    side_arr = side_s.reindex(idx).fillna(0).to_numpy(int)
    ny_dates = idx.tz_convert(NY).normalize()

    equity = capital
    eq_curve = np.empty(len(idx))
    trades: list[dict] = []
    pos = None
    losses_in_row = 0
    paused_until = None
    half = costs.spread_pct / 2 + costs.slippage_pct

    def close_position(i: int, price: float, reason: str):
        nonlocal equity, pos, losses_in_row, paused_until
        s = pos["side"]
        exit_px = price * (1 - s * half)               # pagar medio spread al salir
        gross = s * (exit_px - pos["entry"]) * pos["units"]
        nights = int((ny_dates[i] - ny_dates[pos["i"]]).days)
        swap_rate = costs.swap_long_pct_night if s > 0 else costs.swap_short_pct_night
        swap = nights * swap_rate * pos["entry"] * pos["units"]
        comm = costs.commission_pct * (pos["entry"] + exit_px) * pos["units"]
        pnl = gross - swap - comm
        equity += pnl
        r_mult = pnl / pos["risk_amount"]
        trades.append({
            "entry_time": idx[pos["i"]], "exit_time": idx[i], "side": s, "setup": pos["setup"],
            "entry": pos["entry"], "exit": exit_px, "stop_initial": pos["sl0"], "take_profit": pos["tp"],
            "units": pos["units"], "risk_amount": pos["risk_amount"], "pnl": pnl, "r_multiple": r_mult,
            "swap": swap, "commission": comm, "nights": nights, "reason": reason, "equity_after": equity,
        })
        if pnl < 0:
            losses_in_row += 1
            if losses_in_row >= max_consecutive_losses:
                paused_until = idx[i] + pd.Timedelta(hours=pause_hours)
                losses_in_row = 0
        else:
            losses_in_row = 0
        pos = None

    for i in range(len(idx)):
        # 1) gestionar la posición abierta con la vela i
        if pos is not None and i > pos["i"] - 1:
            s, sl, tp = pos["side"], pos["sl"], pos["tp"]
            if s > 0:
                if o[i] <= sl:
                    close_position(i, o[i], "stop_gap")
                elif l[i] <= sl:
                    close_position(i, sl, "trailing" if pos["trail_on"] else "stop")
                elif o[i] >= tp:
                    close_position(i, o[i], "tp_gap")
                elif h[i] >= tp:
                    close_position(i, tp, "take_profit")
            else:
                if o[i] >= sl:
                    close_position(i, o[i], "stop_gap")
                elif h[i] >= sl:
                    close_position(i, sl, "trailing" if pos["trail_on"] else "stop")
                elif o[i] <= tp:
                    close_position(i, o[i], "tp_gap")
                elif l[i] <= tp:
                    close_position(i, tp, "take_profit")
            # trailing con la vela ya cerrada
            if pos is not None and trailing:
                if s > 0:
                    pos["extreme"] = max(pos["extreme"], h[i])
                    if not pos["trail_on"] and pos["extreme"] >= pos["entry"] + pos["r_dist"]:
                        pos["trail_on"] = True
                        pos["sl"] = max(pos["sl"], pos["entry"])
                    if pos["trail_on"] and not np.isnan(atr[i]):
                        pos["sl"] = max(pos["sl"], pos["extreme"] - risk.sl_atr_mult * atr[i])
                else:
                    pos["extreme"] = min(pos["extreme"], l[i])
                    if not pos["trail_on"] and pos["extreme"] <= pos["entry"] - pos["r_dist"]:
                        pos["trail_on"] = True
                        pos["sl"] = min(pos["sl"], pos["entry"])
                    if pos["trail_on"] and not np.isnan(atr[i]):
                        pos["sl"] = min(pos["sl"], pos["extreme"] + risk.sl_atr_mult * atr[i])

        # 2) nueva entrada en la apertura de i+1 si hay señal al cierre de i
        if (pos is None and side_arr[i] != 0 and i + 1 < len(idx) and not np.isnan(atr[i]) and atr[i] > 0
                and (paused_until is None or idx[i] >= paused_until)):
            s = int(side_arr[i])
            entry = o[i + 1] * (1 + s * half)
            r_dist = risk.sl_atr_mult * atr[i]
            risk_amount = equity * risk_pct
            pos = {
                "i": i + 1, "side": s, "entry": entry, "r_dist": r_dist,
                "sl": entry - s * r_dist, "sl0": entry - s * r_dist,
                "tp": entry + s * r_dist * risk.min_reward_risk,
                "units": risk_amount / r_dist, "risk_amount": risk_amount,
                "extreme": entry, "trail_on": False, "setup": setup_s.iloc[i] if len(setup_s) else "",
            }
        # equity marcada a mercado al cierre
        mtm = 0.0
        if pos is not None and i >= pos["i"]:
            mtm = pos["side"] * (c[i] - pos["entry"]) * pos["units"]
        eq_curve[i] = equity + mtm

    if pos is not None:
        close_position(len(idx) - 1, c[-1], "end_of_data")
        eq_curve[-1] = equity

    cols = ["entry_time", "exit_time", "side", "setup", "entry", "exit", "stop_initial", "take_profit", "units",
            "risk_amount", "pnl", "r_multiple", "swap", "commission", "nights", "reason", "equity_after"]
    return BacktestResult(pd.DataFrame(trades, columns=cols), pd.Series(eq_curve, index=idx, name="equity"), capital)
