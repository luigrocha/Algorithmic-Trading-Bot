"""Métricas de backtest y criterios para pasar a paper trading (ver el plan)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import BacktestResult

PAPER_CRITERIA = {
    "profit_factor": (">=", 1.3),
    "sharpe": (">=", 1.0),
    "max_drawdown": ("<=", 0.15),
    "trades": (">=", 100),
    "win_rate": (">=", 0.40),
}


def compute_metrics(res: BacktestResult, benchmark_close: pd.Series | None = None) -> dict:
    t, eq = res.trades, res.equity
    n = len(t)
    wins, losses = t.loc[t.pnl > 0, "pnl"].sum(), -t.loc[t.pnl < 0, "pnl"].sum()
    daily = eq.resample("1D").last().dropna()
    rets = daily.pct_change().dropna()
    sharpe = float(rets.mean() / rets.std() * np.sqrt(252)) if len(rets) > 1 and rets.std() > 0 else 0.0
    dd = (eq / eq.cummax() - 1).min() if len(eq) else 0.0
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9) if len(eq) > 1 else 1.0
    final = float(eq.iloc[-1]) if len(eq) else res.initial_capital
    m = {
        "trades": n,
        "win_rate": float((t.pnl > 0).mean()) if n else 0.0,
        "profit_factor": float(wins / losses) if losses > 0 else (float("inf") if wins > 0 else 0.0),
        "expectancy_r": float(t.r_multiple.mean()) if n else 0.0,
        "avg_win_r": float(t.loc[t.pnl > 0, "r_multiple"].mean()) if (t.pnl > 0).any() else 0.0,
        "avg_loss_r": float(t.loc[t.pnl < 0, "r_multiple"].mean()) if (t.pnl < 0).any() else 0.0,
        "total_return": final / res.initial_capital - 1,
        "cagr": (final / res.initial_capital) ** (1 / years) - 1 if final > 0 else -1.0,
        "sharpe": sharpe,
        "max_drawdown": float(-dd),
        "costs_paid": float((t.swap + t.commission).sum()) if n else 0.0,
        "exit_reasons": t.reason.value_counts().to_dict() if n else {},
    }
    if benchmark_close is not None and len(benchmark_close) > 1:
        b = benchmark_close.dropna()
        m["buy_hold_return"] = float(b.iloc[-1] / b.iloc[0] - 1)
        b_rets = b.resample("1D").last().dropna().pct_change().dropna()
        m["buy_hold_sharpe"] = float(b_rets.mean() / b_rets.std() * np.sqrt(252)) if b_rets.std() > 0 else 0.0
    return m


def evaluate_criteria(m: dict, criteria: dict = PAPER_CRITERIA) -> dict[str, bool]:
    out = {}
    for k, (op, thr) in criteria.items():
        v = m.get(k, 0)
        out[k] = v >= thr if op == ">=" else v <= thr
    if "buy_hold_sharpe" in m:
        out["beats_buy_hold_sharpe"] = m["sharpe"] > m["buy_hold_sharpe"]
    return out
