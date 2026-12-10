import pandas as pd
import pytest

from xtb_signals.overlay import OverlayParams, completed_sessions, format_timing, timing_signal


def daily(closes):
    idx = pd.bdate_range("2025-01-02", periods=len(closes))
    c = pd.Series(closes, index=idx, dtype=float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0})


def test_buy_signal_when_trend_starts():
    # 250 días bajistas y luego un salto que pone el cierre por encima de la EMA200 con EMA50 > EMA200
    closes = [100 - 0.1 * i for i in range(230)] + [75 + 1.5 * i for i in range(60)]
    d = daily(closes)
    from xtb_signals.overlay import trend_weights
    w = trend_weights(d)
    first_on = w[w == 1.0].index[0]
    s = timing_signal(d.loc[:first_on], "NVDA.US", 10_000)
    assert s.changed and s.weight == 1.0 and s.prev_weight == 0.5
    assert s.tactical_shares == int(5_000 // s.close)
    txt = format_timing(s)
    assert txt.startswith("COMPRA NVDA.US") and "no CFD" in txt


def test_no_change_and_short_history():
    d = daily([100.0] * 260)
    s = timing_signal(d, "GOOG.US", 4_000, OverlayParams(0.5, 0.5))
    assert not s.changed and s.target_shares == 20
    assert "sin cambios" in format_timing(s)
    with pytest.raises(ValueError):
        timing_signal(daily([100.0] * 150), "GOOG.US", 4_000)


def test_completed_sessions_drops_today_before_close():
    d = daily([1.0] * 3)
    today = d.index[-1]
    before = pd.Timestamp(f"{today.date()} 15:00", tz="America/New_York")
    after = pd.Timestamp(f"{today.date()} 16:30", tz="America/New_York")
    assert len(completed_sessions(d, before)) == 2
    assert len(completed_sessions(d, after)) == 3
