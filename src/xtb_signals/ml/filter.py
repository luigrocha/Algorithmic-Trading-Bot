"""Filtro LightGBM sobre candidatos de tendencia, con validación purgada y walk-forward.

Flujo por bloque del walk-forward:
1. Entrenamiento = candidatos de la ventana cuya etiqueta se resolvió ANTES del
   inicio del test (purga: no se usa ninguna etiqueta que mire dentro del test).
2. Dentro del entrenamiento, validación cruzada hacia delante (también purgada)
   para obtener probabilidades fuera de muestra y elegir el umbral: el que
   maximiza la esperanza en R de los candidatos aceptados con un mínimo de
   muestras. El umbral prima la precisión (pocos falsos positivos).
3. Modelo final con todo el entrenamiento; se aplica al test y las señales
   aceptadas pasan por el mismo motor de backtest (costes, trailing, breaker).
El último bloque (hold-out) se evalúa una sola vez al final.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..backtest.engine import BacktestResult, CostModel, run_backtest
from ..backtest.metrics import compute_metrics
from ..models import RiskConfig
from ..strategy import BaselineParams, baseline_signals
from .dataset import candidate_sides, ml_features
from .labels import triple_barrier


@dataclass(frozen=True)
class MLFilterParams:
    horizon: int = 30                      # velas para resolver la etiqueta
    inner_folds: int = 4
    accept_quantiles: tuple = (0.70, 0.80, 0.90, 0.95)   # aceptar el top 30/20/10/5 % de probabilidades
    min_accepted: int = 40                 # mínimo de candidatos aceptados en la validación interna
    min_val_auc: float = 0.52              # sin poder predictivo en validación: no operar el bloque
    lgbm: dict = field(default_factory=lambda: {
        "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 50,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0, "verbose": -1,
    })
    seed: int = 7


def build_dataset(frame: pd.DataFrame, risk: RiskConfig, p: MLFilterParams) -> pd.DataFrame:
    side = candidate_sides(frame)
    base = baseline_signals(frame, BaselineParams())["side"]
    x = ml_features(frame, side, base)
    lab = triple_barrier(frame, side, risk.sl_atr_mult, risk.min_reward_risk, p.horizon)
    ds = x.join(lab)
    ds["pos"] = np.arange(len(ds))
    return ds[(side != 0) & ds["label"].notna()]


def _model(p: MLFilterParams):
    import lightgbm as lgb
    return lgb.LGBMClassifier(random_state=p.seed, **p.lgbm)


def _features(ds: pd.DataFrame) -> pd.DataFrame:
    from .dataset import ML_FEATURES
    return ds[ML_FEATURES]


def fit_filter(train: pd.DataFrame, p: MLFilterParams) -> dict:
    """Entrena y elige umbral con validación interna hacia delante y purgada."""
    n = len(train)
    edges = np.linspace(0, n, p.inner_folds + 2, dtype=int)   # el primer tramo solo entrena
    oos_p = pd.Series(np.nan, index=train.index)
    for k in range(1, len(edges) - 1):
        val = train.iloc[edges[k]:edges[k + 1]]
        if val.empty:
            continue
        first_pos = val["pos"].iloc[0]
        fit = train.iloc[:edges[k]]
        fit = fit[fit["end_idx"] < first_pos]                    # purga
        if fit["label"].nunique() < 2 or len(fit) < 200:
            continue
        m = _model(p).fit(_features(fit), fit["label"].astype(int))
        oos_p.loc[val.index] = m.predict_proba(_features(val))[:, 1]
    scored = train.assign(prob=oos_p).dropna(subset=["prob"])
    best = {"threshold": float("inf"), "val_exp_r": float("nan"), "val_precision": float("nan"), "val_n": 0}
    base_rate = float(scored["label"].mean()) if len(scored) else float("nan")
    for q in p.accept_quantiles:
        if scored.empty:
            break
        thr = float(scored["prob"].quantile(q))
        acc = scored[scored["prob"] >= thr]
        if len(acc) < p.min_accepted:
            continue
        exp_r = float(acc["ret_r"].mean())
        if exp_r > (best["val_exp_r"] if np.isfinite(best["val_exp_r"]) else -np.inf):
            best = {"threshold": thr, "val_exp_r": exp_r, "val_precision": float(acc["label"].mean()),
                    "val_n": int(len(acc)), "quantile": q}
    # sin ventaja en validación interna (esperanza <= 0): no operar este bloque
    if not np.isfinite(best["val_exp_r"]) or best["val_exp_r"] <= 0:
        best["threshold"] = float("inf")
    auc = float("nan")
    if len(scored) and scored["label"].nunique() == 2:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(scored["label"], scored["prob"]))
    if not (auc >= p.min_val_auc):
        best["threshold"] = float("inf")
    model = _model(p).fit(_features(train), train["label"].astype(int)) if train["label"].nunique() == 2 else None
    return {"model": model, "base_rate": base_rate, "val_auc": auc, **best}


def _apply(frame: pd.DataFrame, ds: pd.DataFrame, fitted: dict, start, end) -> pd.Series:
    sig = pd.Series(0, index=frame.index, dtype=int)
    block = ds[(ds.index >= start) & (ds.index < end)]
    if fitted["model"] is None or block.empty or not np.isfinite(fitted["threshold"]):
        return sig
    prob = fitted["model"].predict_proba(_features(block))[:, 1]
    acc = block.index[prob >= fitted["threshold"]]
    sig.loc[acc] = block.loc[acc, "side"].astype(int)
    return sig


def _block_trades(frame, sig, start, end, risk, costs, capital, warmup_bars=5):
    ctx = frame[(frame.index < end)]
    first = ctx.index.searchsorted(start)
    ctx = ctx.iloc[max(0, first - warmup_bars):]
    s = sig.reindex(ctx.index).fillna(0).astype(int)
    s[s.index < start] = 0
    res = run_backtest(ctx, s, risk, costs, capital)
    return res.trades[res.trades.entry_time >= start], res.equity[res.equity.index >= start]


def walk_forward_ml(frame: pd.DataFrame, train: str = "1095D", test: str = "182D", holdout: str = "365D",
                    risk: RiskConfig = RiskConfig(), costs: CostModel = CostModel(), capital: float = 10_000.0,
                    params: MLFilterParams = MLFilterParams(), evaluate_holdout: bool = True) -> dict:
    ds = build_dataset(frame, risk, params)
    end = frame.index[-1]
    holdout_start = end - pd.Timedelta(holdout)
    folds, oos = [], []
    test_start = frame.index[0] + pd.Timedelta(train)
    pos_of = pd.Series(np.arange(len(frame)), index=frame.index)

    def train_set(t0):
        start_pos = pos_of.iloc[pos_of.index.searchsorted(t0)]
        tr = ds[(ds.index >= t0 - pd.Timedelta(train)) & (ds.index < t0)]
        return tr[tr["end_idx"] < start_pos]

    while test_start + pd.Timedelta(test) <= holdout_start + pd.Timedelta("1D"):
        test_end = min(test_start + pd.Timedelta(test), holdout_start)
        fitted = fit_filter(train_set(test_start), params)
        sig = _apply(frame, ds, fitted, test_start, test_end)
        t, _ = _block_trades(frame, sig, test_start, test_end, risk, costs, capital)
        oos.append(t)
        blk = ds[(ds.index >= test_start) & (ds.index < test_end)]
        folds.append({"test_start": test_start, "test_end": test_end, "threshold": fitted["threshold"],
                      "quantile": fitted.get("quantile"), "val_auc": fitted["val_auc"],
                      "val_precision": fitted["val_precision"], "base_rate": fitted["base_rate"],
                      "val_exp_r": fitted["val_exp_r"], "candidates": len(blk),
                      "accepted": int((sig != 0).sum()), "trades": len(t),
                      "pnl": float(t.pnl.sum()) if len(t) else 0.0})
        test_start = test_end
    out = {"folds": pd.DataFrame(folds), "oos_trades": pd.concat(oos) if oos else pd.DataFrame(),
           "holdout_start": holdout_start, "dataset": ds}
    if evaluate_holdout:
        fitted = fit_filter(train_set(holdout_start), params)
        sig = _apply(frame, ds, fitted, holdout_start, end + pd.Timedelta("1s"))
        t, eq = _block_trades(frame, sig, holdout_start, end + pd.Timedelta("1s"), risk, costs, capital)
        m = compute_metrics(BacktestResult(t, eq, capital), frame.loc[frame.index >= holdout_start, "close"])
        out["holdout"] = {"trades": t, "metrics": m, "threshold": fitted["threshold"], "val_auc": fitted["val_auc"]}
    return out


def oos_equity_metrics(trades: pd.DataFrame, frame: pd.DataFrame, start, end, capital: float = 10_000.0,
                       benchmark: bool = True) -> dict:
    """Métricas de la secuencia de operaciones fuera de muestra encadenadas (interés compuesto por R)."""
    idx = frame.index[(frame.index >= start) & (frame.index < end)]
    eq = pd.Series(np.nan, index=idx)
    equity = capital
    if len(trades):
        t = trades.sort_values("exit_time")
        # reescalar: cada operación arriesga el 1 % del capital vigente
        growth = 1 + t["pnl"] / (t["equity_after"] - t["pnl"])
        cum = capital * growth.cumprod()
        eq.loc[eq.index[0]] = capital
        for ts, v in zip(t["exit_time"], cum):
            if ts in eq.index:
                eq.loc[ts] = v
        equity = float(cum.iloc[-1])
    eq.iloc[0] = capital
    eq = eq.ffill()
    res = BacktestResult(trades if len(trades) else pd.DataFrame(columns=["pnl", "r_multiple", "swap", "commission", "reason"]),
                         eq, capital)
    return compute_metrics(res, frame.loc[idx, "close"] if benchmark else None)
