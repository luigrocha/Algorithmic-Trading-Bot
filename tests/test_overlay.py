import pandas as pd
import pytest

from xtb_signals.overlay import OverlayParams, daily_bars, overlay_metrics, run_overlay, trend_weights
from xtb_signals.data.synthetic import synthetic_session_bars

D = pd.bdate_range("2024-01-02", periods=5)


def daily(opens, closes):
    return pd.DataFrame({"open": opens, "close": closes, "high": closes, "low": closes, "volume": 1.0}, index=D[:len(opens)])


def test_full_weight_matches_buy_and_hold_after_entry():
    d = daily([100, 101, 103, 102], [100, 102, 101, 105])
    res = run_overlay(d, pd.Series(1.0, index=d.index), OverlayParams(1, 0))
    # decidido al cierre del día 0, se entra en la apertura del día 1
    assert res.ret.iloc[0] == 0 and res.ret.iloc[1] == pytest.approx(102 / 101 - 1)
    assert res.equity.iloc[-1] == pytest.approx(102 / 101 * 105 / 102)


def test_signal_executes_next_open_and_pays_turnover():
    d = daily([100, 100, 110, 110], [100, 100, 110, 121])
    w = pd.Series([0.0, 1.0, 1.0, 1.0], index=d.index)
    res = run_overlay(d, w, OverlayParams(0, 1, cost_per_turnover=0.01))
    # el salto de apertura del día 2 (100 -> 110) no se captura: el peso entra en esa apertura
    assert res.ret.iloc[2] == pytest.approx(-0.01)
    assert res.ret.iloc[3] == pytest.approx(0.1)


def test_trend_weights_and_daily_bars():
    d = daily_bars(synthetic_session_bars(days=400, seed=4))
    assert d.index.is_monotonic_increasing and len(d) == 400
    w = trend_weights(d, OverlayParams(0.5, 0.5))
    assert set(w.unique()) <= {0.5, 1.0} and (w.iloc[:199] == 0.5).all()
    m = overlay_metrics(run_overlay(d, w, OverlayParams(0.5, 0.5)))
    assert 0.5 <= m["avg_weight"] <= 1.0
