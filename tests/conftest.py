import numpy as np
import pandas as pd
import pytest


def make_session_bars(days=5, start="2024-03-04", seed=0, price=100.0):
    """Velas de 15m en sesión regular (09:30-16:00 ET), días laborables."""
    rng = np.random.default_rng(seed)
    idx = []
    for d in pd.bdate_range(start, periods=days):
        local = pd.date_range(f"{d.date()} 09:30", f"{d.date()} 15:45", freq="15min", tz="America/New_York")
        idx.extend(local.tz_convert("UTC"))
    idx = pd.DatetimeIndex(idx, name="ts")
    close = price + np.cumsum(rng.normal(0, 0.2, len(idx)))
    open_ = np.concatenate([[price], close[:-1]])
    high = np.maximum(open_, close) + 0.1
    low = np.minimum(open_, close) - 0.1
    vol = rng.integers(1000, 5000, len(idx)).astype(float)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


@pytest.fixture
def bars():
    return make_session_bars()
