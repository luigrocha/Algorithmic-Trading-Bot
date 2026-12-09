from datetime import datetime

from conftest import make_session_bars
from xtb_signals import cli
from xtb_signals.data import ParquetStore


class FakeProvider:
    def __init__(self):
        self.bars = make_session_bars(days=10, start="2026-11-02")

    def fetch_bars(self, symbol, timeframe, start, end):
        s = self.bars
        return s[(s.index >= start) & (s.index < end)]


def test_backfill_writes_all_timeframes(tmp_path, capsys):
    root = str(tmp_path / "data")
    args = cli.argparse.Namespace(config=None, root=root, years=1, assets=["NVDA.US"], feed="sip")
    assert cli.backfill(args, provider=FakeProvider()) == 0
    store = ParquetStore(root)
    assert len(store.read("NVDA.US", "15m")) == 260
    assert len(store.read("NVDA.US", "1h")) == 70
    assert len(store.read("NVDA.US", "4h")) == 20
    # segunda pasada incremental: no duplica
    assert cli.backfill(args, provider=FakeProvider()) == 0
    assert len(store.read("NVDA.US", "15m")) == 260
    assert "NVDA.US: 260 velas 15m" in capsys.readouterr().out


def test_demo_signal_console(tmp_path, capsys):
    code = cli.main(["demo-signal", "--asset", "NVDA.US", "--side", "BUY", "--price", "180", "--atr", "2.5",
                     "--capital", "10000", "--journal", str(tmp_path / "j.jsonl")])
    assert code == 0
    assert "COMPRA NVDA.US" in capsys.readouterr().out


def test_demo_signal_rejected_by_risk(tmp_path, capsys):
    code = cli.main(["demo-signal", "--asset", "US100", "--side", "SELL", "--price", "500", "--atr", "3",
                     "--capital", "10000", "--journal", str(tmp_path / "j.jsonl")])
    assert code == 2
    assert "xtb_price" in capsys.readouterr().err


def test_backfill_hourly_base(tmp_path):
    from xtb_signals.data import resample_bars

    class HourlyProvider(FakeProvider):
        def fetch_bars(self, symbol, timeframe, start, end):
            assert timeframe == "1h"
            h = resample_bars(self.bars, "1h")
            return h[(h.index >= start) & (h.index < end)]

    root = str(tmp_path / "data")
    args = cli.argparse.Namespace(config=None, root=root, years=5, assets=["GOOG.US"], feed="sip",
                                  provider="yahoo", base_tf="1h")
    assert cli.backfill(args, provider=HourlyProvider()) == 0
    store = ParquetStore(root)
    assert len(store.read("GOOG.US", "1h")) == 70 and len(store.read("GOOG.US", "4h")) == 20
    assert store.read("GOOG.US", "15m").empty
