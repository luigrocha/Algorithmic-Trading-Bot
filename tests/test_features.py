import numpy as np
import pandas as pd
import pytest

from xtb_signals.data import resample_bars
from xtb_signals.data.synthetic import synthetic_session_bars
from xtb_signals.features import FEATURE_COLUMNS, add_higher_timeframe, compute_features
from xtb_signals.features.indicators import atr, ema, rsi


@pytest.fixture(scope="module")
def bars15():
    return synthetic_session_bars(days=60, seed=3)


def test_all_mandatory_features_present(bars15):
    f = compute_features(bars15)
    assert set(FEATURE_COLUMNS) <= set(f.columns)
    assert f[FEATURE_COLUMNS].iloc[250:].notna().all().all()


def test_ema_matches_definition():
    s = pd.Series(np.arange(1, 41, dtype=float))
    e = ema(s, 20)
    assert e.iloc[:19].isna().all()
    k = 2 / 21
    manual = s.iloc[0]
    for x in s.iloc[1:]:
        manual = k * x + (1 - k) * manual
    assert e.iloc[-1] == pytest.approx(manual)


def test_rsi_bounds_and_extremes():
    up = pd.Series(np.arange(1, 60, dtype=float))
    assert rsi(up).iloc[-1] == 100
    noise = pd.Series(np.random.default_rng(0).normal(0, 1, 500)).cumsum() + 100
    r = rsi(noise).dropna()
    assert r.between(0, 100).all()


def test_atr_constant_range():
    n = 50
    df = pd.DataFrame({"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0}, index=range(n))
    assert atr(df).iloc[-1] == pytest.approx(2.0)


def test_features_are_causal(bars15):
    f1 = compute_features(bars15)
    altered = bars15.copy()
    altered.iloc[600:] *= 1.5          # cambiar el futuro no debe cambiar el pasado
    f2 = compute_features(altered)
    pd.testing.assert_frame_equal(f1.iloc[:600][FEATURE_COLUMNS], f2.iloc[:600][FEATURE_COLUMNS])


def test_higher_timeframe_has_no_lookahead(bars15):
    h1 = compute_features(resample_bars(bars15, "1h"))
    h4 = compute_features(resample_bars(bars15, "4h"))
    m = add_higher_timeframe(h1, "1h", h4, "4h")
    local = m.index.tz_convert("America/New_York")
    # la vela 1h de 12:30 cierra a 13:30: todavía no ve la 4h de 09:30 (cierra 13:30) -> sí la ve
    # la vela 1h de 11:30 cierra a 12:30: solo ve la 4h del día anterior
    day = local.normalize()[300]
    at_1130 = m[(local.normalize() == day) & (local.hour == 11)].iloc[0]
    at_1230 = m[(local.normalize() == day) & (local.hour == 12)].iloc[0]
    h4_local = h4.index.tz_convert("America/New_York")
    prev_close = h4[(h4_local.normalize() < day)].iloc[-1]["close"]
    morning = h4[(h4_local.normalize() == day) & (h4_local.hour == 9)].iloc[0]["close"]
    assert at_1130["htf_close"] == prev_close
    assert at_1230["htf_close"] == morning
    # la vela 4h de 13:30 cierra a las 16:00 y la ve la vela 1h de 15:30
    at_1530 = m[(local.normalize() == day) & (local.hour == 15)].iloc[0]
    afternoon = h4[(h4_local.normalize() == day) & (h4_local.hour == 13)].iloc[0]["close"]
    assert at_1530["htf_close"] == afternoon
