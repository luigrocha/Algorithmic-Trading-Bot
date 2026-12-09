from datetime import datetime, timezone

import pandas as pd

from conftest import make_session_bars
from xtb_signals.data import ParquetStore, check_bars, resample_bars
from xtb_signals.data.providers import AlpacaProvider


def test_resample_1h_aligned_to_session(bars):
    h = resample_bars(bars, "1h")
    local = h.index.tz_convert("America/New_York")
    day = local[local.date == local[0].date()]
    assert [t.strftime("%H:%M") for t in day] == ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]
    first = bars.iloc[:4]
    row = h.iloc[0]
    assert row.open == first.open.iloc[0] and row.close == first.close.iloc[-1]
    assert row.high == first.high.max() and row.low == first.low.min() and row.volume == first.volume.sum()


def test_resample_4h_two_bars_per_day(bars):
    f = resample_bars(bars, "4h")
    local = f.index.tz_convert("America/New_York")
    assert sorted({t.strftime("%H:%M") for t in local}) == ["09:30", "13:30"]
    assert len(f) == 2 * 5
    assert f.volume.sum() == bars.volume.sum()


def test_resample_across_dst():
    b = make_session_bars(days=6, start="2024-03-07")   # cambio de hora en EE. UU. el 10-03-2024
    local = resample_bars(b, "1h").index.tz_convert("America/New_York")
    assert {t.strftime("%H:%M") for t in local if t.hour == 9} == {"09:30"}


def test_quality_clean(bars):
    r = check_bars(bars)
    assert r.ok, r.issues


def test_quality_detects_problems(bars):
    bad = bars.copy()
    bad.iloc[10, bad.columns.get_loc("high")] = bad.iloc[10]["low"] - 1
    bad = pd.concat([bad, bad.iloc[[5]]]).sort_index()
    bad = bad.drop(bad.index[40:60])
    r = check_bars(bad)
    assert r.duplicates == 1 and r.invalid_ohlc >= 1 and r.session_gaps >= 20 and not r.ok


def test_quality_detects_unadjusted_split(bars):
    b = bars.copy()
    b.iloc[60:, :4] = b.iloc[60:, :4] / 10
    assert check_bars(b).price_jumps >= 1


def test_store_roundtrip_is_idempotent(tmp_path, bars):
    s = ParquetStore(str(tmp_path))
    s.write("NVDA.US", "15m", bars)
    s.write("NVDA.US", "15m", bars.iloc[50:])     # solapado
    out = s.read("NVDA.US", "15m")
    pd.testing.assert_frame_equal(out, bars, check_freq=False, check_names=False)
    assert s.last_timestamp("NVDA.US", "15m") == bars.index.max()


def test_store_splits_by_year(tmp_path):
    b = make_session_bars(days=4, start="2024-12-30")
    s = ParquetStore(str(tmp_path))
    s.write("GOOG.US", "15m", b)
    assert s.years("GOOG.US", "15m") == [2024, 2025]


def test_alpaca_paginates_and_normalises():
    pages = [
        {"bars": [{"t": "2024-03-04T14:30:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100, "n": 3, "vw": 1.2}],
         "next_page_token": "abc"},
        {"bars": [{"t": "2024-03-04T14:45:00Z", "o": 1.5, "h": 2, "l": 1, "c": 1.8, "v": 50}], "next_page_token": None},
    ]
    seen = []

    class Resp:
        def __init__(self, data, code=200):
            self.data, self.status_code = data, code

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    class Sess:
        def __init__(self):
            self.n = 0

        def get(self, url, params, headers, timeout):
            seen.append((url, dict(params), headers))
            self.n += 1
            if self.n == 1:
                return Resp({}, 429)
            return Resp(pages[self.n - 2])

    p = AlpacaProvider("K", "S", session=Sess(), sleep=lambda s: None)
    df = p.fetch_bars("NVDA", "15m", datetime(2024, 3, 4), datetime(2024, 3, 5, tzinfo=timezone.utc))
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 2 and str(df.index.tz) == "UTC"
    url, params, headers = seen[-1]
    assert url.endswith("/v2/stocks/NVDA/bars")
    assert params["timeframe"] == "15Min" and params["adjustment"] == "all" and params["page_token"] == "abc"
    assert params["start"] == "2024-03-04T00:00:00Z"
    assert headers["APCA-API-KEY-ID"] == "K"


def test_yahoo_provider_normalises_frame():
    from xtb_signals.data.providers import YahooProvider

    calls = {}

    def fake_download(symbol, **kw):
        calls.update(kw, symbol=symbol)
        idx = pd.DatetimeIndex(["2024-03-04 09:30", "2024-03-04 10:30"], tz="America/New_York", name="Datetime")
        cols = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Volume"], [symbol]])
        return pd.DataFrame([[1, 2, 0.5, 1.5, 10], [1.5, 2, 1, 1.8, 20]], index=idx, columns=cols)

    df = YahooProvider(download=fake_download).fetch_bars("NVDA", "1h", datetime(2024, 3, 1), datetime(2024, 3, 5))
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert str(df.index.tz) == "UTC" and df.index[0] == pd.Timestamp("2024-03-04 14:30", tz="UTC")
    assert calls["interval"] == "1h" and calls["auto_adjust"] is True and calls["symbol"] == "NVDA"
