from datetime import datetime, timezone

import pytest

from xtb_signals.config import load_config
from xtb_signals.models import RiskConfig, Side, Signal
from xtb_signals.risk import RiskRejected, build_ticket

ASSETS, RISK = load_config()
NOW = datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)


def sig(asset, side, price, atr):
    return Signal(asset=asset, side=side, price=price, atr=atr, timeframe="1h", created_at=NOW)


def test_long_stock_levels_and_size():
    t = build_ticket(sig("NVDA.US", Side.BUY, 180.0, 2.5), ASSETS["NVDA.US"], capital=10_000, risk=RISK)
    assert t.stop_loss == 175.0          # 2 x ATR
    assert t.take_profit == 190.0        # 1:2
    assert t.trailing_trigger == 185.0   # 1:1
    assert t.volume == 20                # 100 USD / 5 USD por acción
    assert t.risk_amount == 100.0
    assert t.risk_pct <= RISK.risk_pct


def test_short_mirrors_levels():
    t = build_ticket(sig("GOOG.US", Side.SELL, 300.0, 3.0), ASSETS["GOOG.US"], capital=10_000, risk=RISK)
    assert t.stop_loss == 306.0 and t.take_profit == 288.0 and t.trailing_trigger == 294.0


def test_volume_rounds_down_never_exceeds_risk():
    t = build_ticket(sig("NVDA.US", Side.BUY, 180.0, 2.6), ASSETS["NVDA.US"], capital=10_000, risk=RISK)
    assert t.volume == 19 and t.risk_amount <= 100.0


def test_rejects_when_min_lot_exceeds_risk():
    with pytest.raises(RiskRejected):
        build_ticket(sig("NVDA.US", Side.BUY, 180.0, 30.0), ASSETS["NVDA.US"], capital=1_000, risk=RISK)


def test_rejects_risk_above_cap():
    with pytest.raises(RiskRejected):
        build_ticket(sig("NVDA.US", Side.BUY, 180.0, 2.5), ASSETS["NVDA.US"], capital=10_000, risk=RISK, risk_pct=0.03)


def test_proxy_requires_xtb_price_and_translates_percent():
    spec = ASSETS["US100"]
    s = sig("US100", Side.BUY, 500.0, 2.5)   # QQQ: SL = 1 %
    with pytest.raises(RiskRejected):
        build_ticket(s, spec, capital=50_000, risk=RISK)
    t = build_ticket(s, spec, capital=50_000, risk=RISK, xtb_price=21_000.0)
    assert t.entry == 21_000.0
    assert t.stop_loss == 20_790.0 and t.take_profit == 21_420.0
    # 500 USD / (210 puntos x 20 USD) = 0,119 -> 0,11 lotes
    assert t.volume == 0.11
    assert t.risk_amount <= 500.0
    assert t.notes


def test_config_rejects_protocol_violations(tmp_path):
    bad = tmp_path / "a.yaml"
    bad.write_text("assets: {}\nrisk: {risk_pct: 0.01, max_risk_pct: 0.05}\n")
    with pytest.raises(ValueError):
        load_config(bad)
    bad.write_text("assets: {}\nrisk: {min_reward_risk: 1.5}\n")
    with pytest.raises(ValueError):
        load_config(bad)
