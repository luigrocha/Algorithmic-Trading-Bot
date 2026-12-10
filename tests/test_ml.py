import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from xtb_signals.data import resample_bars
from xtb_signals.data.synthetic import synthetic_session_bars
from xtb_signals.ml import MLFilterParams, candidate_sides, ml_features, triple_barrier, walk_forward_ml
from xtb_signals.ml.filter import build_dataset
from xtb_signals.models import RiskConfig
from xtb_signals.strategy import prepare_frame

IDX = pd.date_range("2024-03-04 14:30", periods=6, freq="1h", tz="UTC")


def bars(o, h, l, c):
    n = len(o)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "atr14": 1.0}, index=IDX[:n])


def test_triple_barrier_tp_first_is_one():
    f = bars([100, 100, 101, 103], [100, 101, 104.5, 105], [100, 99.5, 100.5, 102], [100, 100.8, 104, 104])
    lab = triple_barrier(f, pd.Series([1, 0, 0, 0], index=f.index), horizon=3)
    assert lab.label.iloc[0] == 1 and lab.end_idx.iloc[0] == 2 and lab.ret_r.iloc[0] == 2.0


def test_triple_barrier_both_touched_counts_as_stop():
    f = bars([100, 100, 100], [100, 105, 100], [100, 97, 100], [100, 100, 100])
    lab = triple_barrier(f, pd.Series([1, 0, 0], index=f.index), horizon=2)
    assert lab.label.iloc[0] == 0 and lab.ret_r.iloc[0] == -1.0


def test_triple_barrier_short_and_unresolved_tail():
    f = bars([100, 100, 99, 97], [100, 100.5, 99.5, 97.5], [100, 99, 95.5, 95], [100, 99, 96, 96])
    lab = triple_barrier(f, pd.Series([-1, 0, 0, 1], index=f.index), horizon=3)
    assert lab.label.iloc[0] == 1
    assert np.isnan(lab.label.iloc[3])          # sin velas futuras: sin etiqueta


def _frame(days=60, seed=1):
    b = synthetic_session_bars(days=days, seed=seed)
    return prepare_frame(resample_bars(b, "1h"), "1h", resample_bars(b, "4h"))


def test_ml_features_do_not_look_ahead():
    b = synthetic_session_bars(days=300, seed=3)
    f_full = _frame_from(b)
    cut = f_full.index[1500]
    b2 = b.copy()
    b2.loc[b2.index > cut + pd.Timedelta("4h"), ["open", "high", "low", "close"]] *= 1.5
    f_mod = _frame_from(b2)
    x1 = ml_features(f_full, candidate_sides(f_full)).loc[:cut]
    x2 = ml_features(f_mod, candidate_sides(f_mod)).loc[:cut]
    pd.testing.assert_frame_equal(x1, x2)


def _frame_from(b):
    return prepare_frame(resample_bars(b, "1h"), "1h", resample_bars(b, "4h"))


def test_walk_forward_ml_purges_labels_that_reach_into_test(monkeypatch):
    from xtb_signals.ml import filter as flt
    f = _frame_from(synthetic_session_bars(days=700, seed=5))
    seen = []
    real_fit = flt.fit_filter

    def spy(train, p):
        seen.append(train)
        return real_fit(train, p)

    monkeypatch.setattr(flt, "fit_filter", spy)
    p = MLFilterParams(horizon=20, inner_folds=2, min_accepted=10, lgbm={"n_estimators": 20, "verbose": -1})
    wf = flt.walk_forward_ml(f, train="365D", test="120D", holdout="120D", risk=RiskConfig(), params=p)
    starts = list(wf["folds"].test_start) + [wf["holdout_start"]]
    assert len(seen) == len(starts) >= 2
    for tr, ts in zip(seen, starts):
        start_pos = f.index.searchsorted(ts)
        assert len(tr) and (tr.end_idx < start_pos).all()     # ninguna etiqueta se resuelve dentro del test
        assert (tr.index < ts).all()
    if len(wf["oos_trades"]):
        assert (wf["oos_trades"].entry_time >= wf["folds"].test_start.iloc[0]).all()
        assert (wf["oos_trades"].entry_time < wf["holdout_start"]).all()


def test_build_dataset_only_labelled_candidates():
    f = _frame_from(synthetic_session_bars(days=300, seed=2))
    ds = build_dataset(f, RiskConfig(), MLFilterParams(horizon=10))
    assert ds.label.isin([0, 1]).all() and (ds.side != 0).all()
    assert (ds.end_idx > ds.pos).all()
