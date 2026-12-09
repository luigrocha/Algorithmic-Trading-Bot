import numpy as np
import pandas as pd
import pytest

from xtb_signals import cli
from xtb_signals.backtest import CostModel, compute_metrics, evaluate_criteria, run_backtest, walk_forward
from xtb_signals.data import resample_bars
from xtb_signals.data.synthetic import synthetic_session_bars
from xtb_signals.models import RiskConfig
from xtb_signals.strategy import BaselineParams, baseline_signals, prepare_frame

FREE = CostModel(spread_pct=0, commission_pct=0, slippage_pct=0, swap_long_pct_night=0, swap_short_pct_night=0)
IDX = pd.date_range("2024-03-04 14:30", periods=12, freq="1h", tz="UTC")


def frame(opens, highs, lows, closes, atr=1.0):
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes,
                         "volume": 1.0, "atr14": atr}, index=IDX[: len(opens)])


def sig(n, at=0, side=1):
    s = pd.Series(0, index=IDX[:n])
    s.iloc[at] = side
    return s


def test_long_hits_take_profit_at_two_r():
    f = frame([100, 100, 101, 103], [100, 101, 103, 105], [100, 99.5, 100.5, 102], [100, 100.8, 102.8, 104.5])
    res = run_backtest(f, sig(4), RiskConfig(), FREE, capital=10_000)
    t = res.trades.iloc[0]
    assert t.entry == 100 and t.take_profit == 104 and t.reason == "take_profit"
    assert t.r_multiple == pytest.approx(2.0)
    assert res.equity.iloc[-1] == pytest.approx(10_200)


def test_stop_wins_when_bar_touches_both():
    f = frame([100, 100, 100], [100, 105, 100], [100, 97, 100], [100, 100, 100])
    t = run_backtest(f, sig(3), RiskConfig(), FREE).trades.iloc[0]
    assert t.reason == "stop" and t.r_multiple == pytest.approx(-1.0)


def test_gap_through_stop_exits_at_open():
    f = frame([100, 100, 96], [100, 100.5, 96], [100, 99.5, 95], [100, 100, 95.5])
    t = run_backtest(f, sig(3), RiskConfig(), FREE).trades.iloc[0]
    assert t.reason == "stop_gap" and t.exit == 96 and t.r_multiple == pytest.approx(-2.0)


def test_trailing_moves_to_breakeven_after_one_r():
    # entra a 100, llega a 102.2 (>1R): SL a break-even y luego a 102.2 - 2xATR = 100.2.
    # Al caer a 99 sale en +0.1R en vez de -1R
    f = frame([100, 100, 101, 101], [100, 101, 102.2, 101], [100, 99.5, 100.5, 99], [100, 100.8, 101, 99.5])
    t = run_backtest(f, sig(4), RiskConfig(), FREE).trades.iloc[0]
    assert t.reason == "trailing" and t.exit == pytest.approx(100.2) and t.r_multiple == pytest.approx(0.1)
    t2 = run_backtest(f, sig(4), RiskConfig(), FREE, trailing=False).trades.iloc[0]
    assert t2.reason == "end_of_data"


def test_short_mirror():
    f = frame([100, 100, 99, 97], [100, 100.5, 99.5, 97.5], [100, 99, 97, 95.5], [100, 99.2, 97.2, 96])
    t = run_backtest(f, sig(4, side=-1), RiskConfig(), FREE).trades.iloc[0]
    assert t.side == -1 and t.reason == "take_profit" and t.r_multiple == pytest.approx(2.0)


def test_costs_reduce_pnl():
    f = frame([100, 100, 101, 103], [100, 101, 103, 105], [100, 99.5, 100.5, 102], [100, 100.8, 102.8, 104.5])
    costly = CostModel(spread_pct=0.001, slippage_pct=0.0005)
    t = run_backtest(f, sig(4), RiskConfig(), costly).trades.iloc[0]
    assert t.r_multiple < 2.0


def test_risk_per_trade_is_one_percent_of_equity():
    f = frame([100, 100, 100], [100, 100.5, 100], [100, 97, 100], [100, 98, 100])
    t = run_backtest(f, sig(3), RiskConfig(), FREE, capital=50_000).trades.iloc[0]
    assert t.risk_amount == pytest.approx(500) and t.pnl == pytest.approx(-500)


def test_circuit_breaker_pauses_after_three_losses():
    n = 12
    opens = [100.0] * n
    highs = [100.2] * n
    lows = [97.0] * n          # cada vela toca el stop de 2xATR
    f = frame(opens, highs, lows, [100.0] * n)
    s = pd.Series(1, index=IDX[:n])
    res = run_backtest(f, s, RiskConfig(), FREE, max_consecutive_losses=3, pause_hours=5)
    times = list(res.trades.entry_time)
    assert len(times) >= 4
    assert times[3] - times[2] >= pd.Timedelta(hours=5)


def test_one_position_at_a_time():
    f = frame([100] * 6, [100.5] * 6, [99.5] * 6, [100] * 6)
    res = run_backtest(f, pd.Series(1, index=IDX[:6]), RiskConfig(), FREE)
    assert len(res.trades) == 1 and res.trades.iloc[0].reason == "end_of_data"


@pytest.fixture(scope="module")
def synth_frame():
    bars = synthetic_session_bars(days=900, seed=7)
    return prepare_frame(resample_bars(bars, "1h"), "1h", resample_bars(bars, "4h"))


def test_baseline_produces_both_sides_and_setups(synth_frame):
    s = baseline_signals(synth_frame)
    assert (s.side == 1).sum() > 10 and (s.side == -1).sum() > 10
    assert set(s.setup[s.side != 0]) <= {"trend", "reversion"}
    assert (s.side.iloc[:200] == 0).all()   # sin señales antes de tener EMA200


def test_baseline_signals_are_causal(synth_frame):
    s1 = baseline_signals(synth_frame)
    cut = 3000
    s2 = baseline_signals(synth_frame.iloc[:cut])
    pd.testing.assert_series_equal(s1.side.iloc[:cut], s2.side)


def test_metrics_and_criteria(synth_frame):
    res = run_backtest(synth_frame, baseline_signals(synth_frame), RiskConfig(), CostModel())
    m = compute_metrics(res, synth_frame.close)
    assert m["trades"] == len(res.trades) > 0
    assert 0 <= m["win_rate"] <= 1 and m["max_drawdown"] >= 0
    crit = evaluate_criteria(m)
    assert set(crit) >= {"profit_factor", "sharpe", "max_drawdown", "trades", "win_rate"}


def test_walk_forward_keeps_holdout_out(synth_frame):
    wf = walk_forward(synth_frame, train="365D", test="120D", holdout="180D",
                      grid={"rsi_trend_low": [45.0], "min_rel_volume": [1.0], "use_reversion": [True, False]})
    assert len(wf["folds"]) >= 2
    assert (wf["oos_trades"].entry_time < wf["holdout_start"]).all()
    assert (wf["folds"].test_start.diff().dropna() == pd.Timedelta("120D")).all()


def test_cli_synth_backtest_scan(tmp_path, capsys):
    root = str(tmp_path / "data")
    assert cli.main(["synth", "--root", root, "--days", "400", "--assets", "NVDA.US"]) == 0
    assert cli.main(["backtest", "--root", root, "--asset", "NVDA.US"]) == 0
    out = capsys.readouterr().out
    assert "Profit factor" in out and "Criterios para pasar a paper" in out
    args = ["scan", "--root", root, "--capital", "10000", "--assets", "NVDA.US",
            "--journal", str(tmp_path / "j.jsonl"), "--state", str(tmp_path / "s.json")]
    assert cli.main(args) == 0
    assert cli.main(args) == 0    # la segunda pasada no reenvía la misma vela
    out = capsys.readouterr().out
    assert out.count("COMPRA NVDA.US") + out.count("VENTA NVDA.US") <= 1
