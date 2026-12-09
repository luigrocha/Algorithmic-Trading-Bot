"""Walk-forward: elige parámetros en cada ventana de entrenamiento y mide fuera de muestra.

Para el baseline de reglas el "entrenamiento" es una búsqueda en rejilla pequeña;
con el ML de la fase 2 se reutiliza el mismo esqueleto. El último bloque
(hold-out) se reserva y no entra en las ventanas.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import product

import pandas as pd

from ..models import RiskConfig
from ..strategy import BaselineParams, baseline_signals
from .engine import BacktestResult, CostModel, run_backtest
from .metrics import compute_metrics

DEFAULT_GRID = {
    "rsi_trend_low": [40.0, 45.0, 50.0],
    "min_rel_volume": [0.8, 1.0, 1.3],
    "use_reversion": [True, False],
}


def _score(m: dict, min_trades: int) -> float:
    if m["trades"] < min_trades:
        return float("-inf")
    pf = min(m["profit_factor"], 5.0)
    return pf * (1 - m["max_drawdown"])          # rentable y con poco drawdown


def walk_forward(frame: pd.DataFrame, train: str = "730D", test: str = "90D", holdout: str = "365D",
                 grid: dict | None = None, risk: RiskConfig = RiskConfig(), costs: CostModel = CostModel(),
                 capital: float = 10_000.0, min_train_trades: int = 20, warmup_bars: int = 250) -> dict:
    grid = grid or DEFAULT_GRID
    keys = list(grid)
    combos = [dict(zip(keys, vals)) for vals in product(*(grid[k] for k in keys))]
    end = frame.index[-1]
    holdout_start = end - pd.Timedelta(holdout)
    research = frame[frame.index < holdout_start]

    folds = []
    t0 = research.index[0]
    test_start = t0 + pd.Timedelta(train)
    oos_trades = []
    while test_start + pd.Timedelta(test) <= research.index[-1] + pd.Timedelta("1D"):
        test_end = test_start + pd.Timedelta(test)
        tr = research[(research.index >= test_start - pd.Timedelta(train)) & (research.index < test_start)]
        best, best_score = BaselineParams(), float("-inf")
        for combo in combos:
            p = replace(BaselineParams(), **combo)
            m = compute_metrics(run_backtest(tr, baseline_signals(tr, p), risk, costs, capital))
            sc = _score(m, min_train_trades)
            if sc > best_score:
                best, best_score = p, sc
        # el bloque de test arranca con velas previas para calentar indicadores, pero solo opera dentro del test
        ctx = research[research.index < test_end].iloc[-(len(research[(research.index >= test_start) & (research.index < test_end)]) + warmup_bars):]
        sig = baseline_signals(ctx, best)
        sig.loc[sig.index < test_start, "side"] = 0
        res = run_backtest(ctx, sig, risk, costs, capital)
        t = res.trades[res.trades.entry_time >= test_start]
        oos_trades.append(t)
        folds.append({"test_start": test_start, "test_end": test_end, "params": best.to_dict(),
                      "train_score": best_score, **{k: v for k, v in compute_metrics(
                          BacktestResult(t, res.equity[res.equity.index >= test_start], capital)).items()
                          if k in ("trades", "win_rate", "profit_factor", "expectancy_r", "max_drawdown")}})
        test_start = test_end

    all_oos = pd.concat(oos_trades) if oos_trades else pd.DataFrame()
    return {"folds": pd.DataFrame(folds), "oos_trades": all_oos, "holdout_start": holdout_start}
