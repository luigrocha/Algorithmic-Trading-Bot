"""
backtesting/backtrader_runner.py
────────────────────────────────────────────────────────────────────────────
Walk-forward backtesting framework that wires the trained LSTM predictor
into a Backtrader strategy.

Walk-forward logic
──────────────────
  Total data  ──►  [Train window] [Test window] [Train window] [Test window] …
                    (e.g. 252 days)  (63 days)

  Each fold:
    1. Slice train period from full OHLCV DataFrame.
    2. Re-train (or fine-tune) PricePredictor on that slice.
    3. Run Backtrader cerebro on the subsequent test slice.
    4. Collect trade stats: net PnL, Sharpe, max drawdown, win rate.
  Aggregate across folds → final performance report.

Requirements
────────────
  pip install backtrader

Usage
─────
    from backtesting.backtrader_runner import WalkForwardRunner
    from features.indicators import compute_features

    df_4h = ...  # full 4-hour OHLCV DataFrame, columns: open high low close volume

    runner = WalkForwardRunner(
        symbol        = "NVDA.US",
        ohlcv_df      = df_4h,
        train_periods = 252,   # ~1 year of 4h bars  (6 bars/day × 252 days)
        test_periods  =  63,   # ~3 months
        n_folds       =   4,
    )
    report = runner.run()
    print(report.summary())
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import backtrader as bt
    BT_AVAILABLE = True
except ImportError:
    BT_AVAILABLE = False
    logger.warning("backtrader not installed — pip install backtrader")


# ─── result container ────────────────────────────────────────────────────────

@dataclass
class FoldResult:
    fold:          int
    train_start:   pd.Timestamp
    train_end:     pd.Timestamp
    test_start:    pd.Timestamp
    test_end:      pd.Timestamp
    n_trades:      int   = 0
    win_rate:      float = 0.0
    net_pnl:       float = 0.0
    max_drawdown:  float = 0.0
    sharpe:        float = 0.0
    profit_factor: float = 0.0


@dataclass
class BacktestReport:
    symbol:       str
    folds:        list[FoldResult] = field(default_factory=list)

    def summary(self) -> str:
        if not self.folds:
            return "No folds completed."
        avg_sharpe   = np.mean([f.sharpe        for f in self.folds])
        avg_dd       = np.mean([f.max_drawdown  for f in self.folds])
        avg_win      = np.mean([f.win_rate      for f in self.folds])
        total_pnl    = sum(f.net_pnl            for f in self.folds)
        total_trades = sum(f.n_trades           for f in self.folds)
        lines = [
            f"Walk-Forward Report — {self.symbol}",
            f"  Folds         : {len(self.folds)}",
            f"  Total trades  : {total_trades}",
            f"  Total PnL     : {total_pnl:+.2f} USD",
            f"  Avg Sharpe    : {avg_sharpe:.3f}",
            f"  Avg Win rate  : {avg_win:.1%}",
            f"  Avg Max DD    : {avg_dd:.1%}",
        ]
        lines.append("\nPer-fold breakdown:")
        for f in self.folds:
            lines.append(
                f"  Fold {f.fold}: {f.test_start.date()}→{f.test_end.date()} "
                f"trades={f.n_trades} pnl={f.net_pnl:+.2f} "
                f"sharpe={f.sharpe:.2f} win={f.win_rate:.0%}"
            )
        return "\n".join(lines)


# ─── Backtrader data feed ────────────────────────────────────────────────────

def _make_bt_feed(df: pd.DataFrame) -> "bt.feeds.PandasData":
    """Convert an OHLCV DataFrame to a Backtrader data feed."""
    feed_df = df[["open", "high", "low", "close", "volume"]].copy()
    feed_df.index = pd.to_datetime(feed_df.index)
    return bt.feeds.PandasData(dataname=feed_df)


# ─── Backtrader strategy ─────────────────────────────────────────────────────

class LSTMStrategy(bt.Strategy):
    """
    Backtrader strategy driven by pre-computed LSTM signals.

    signals_df : DataFrame indexed like the OHLCV data with columns:
        signal_class  (0=DOWN 1=NEUTRAL 2=UP)
        confidence    (0–1)
        atr           (14-period ATR for position sizing)
    """

    params = dict(
        signals_df    = None,
        min_conf      = 0.65,
        atr_multiplier= 2.0,
        rr_ratio      = 2.0,
        risk_pct      = 0.01,
        printlog      = False,
    )

    def __init__(self) -> None:
        self.signals: pd.DataFrame = self.params.signals_df
        self.order    = None
        self.sl_price = 0.0
        self.tp_price = 0.0
        self.entry    = 0.0
        self.trades:  list[dict] = []

    def log(self, msg: str) -> None:
        if self.params.printlog:
            dt = self.datas[0].datetime.date(0)
            logger.debug("%s  %s", dt, msg)

    def notify_order(self, order: "bt.Order") -> None:
        if order.status in [order.Submitted, order.Accepted]:
            return
        if order.status == order.Completed:
            if order.isbuy():
                self.log(f"BUY  exec @ {order.executed.price:.4f}")
                self.entry = order.executed.price
            else:
                self.log(f"SELL exec @ {order.executed.price:.4f}")
                self.entry = order.executed.price
        self.order = None

    def notify_trade(self, trade: "bt.Trade") -> None:
        if trade.isclosed:
            self.trades.append({
                "pnl":   trade.pnl,
                "pnlcomm": trade.pnlcomm,
            })
            self.log(f"Trade closed PnL={trade.pnl:.2f}")

    def _get_signal(self) -> tuple[int, float, float]:
        """Retrieve today's signal, confidence and ATR."""
        dt = self.datas[0].datetime.datetime(0)
        if self.signals is None or dt not in self.signals.index:
            return 1, 0.0, 0.0
        row = self.signals.loc[dt]
        return int(row["signal_class"]), float(row["confidence"]), float(row.get("atr", 0))

    def next(self) -> None:
        if self.order:
            return

        signal, conf, atr = self._get_signal()

        # Manage open position
        if self.position:
            price = self.data.close[0]
            if self.position.size > 0:  # long
                if price <= self.sl_price or price >= self.tp_price:
                    self.order = self.sell()
            else:  # short
                if price >= self.sl_price or price <= self.tp_price:
                    self.order = self.buy()
            return

        # Entry
        if conf < self.params.min_conf or signal == 1:
            return
        if atr <= 0:
            return

        price     = self.data.close[0]
        sl_dist   = self.params.atr_multiplier * atr
        tp_dist   = sl_dist * self.params.rr_ratio
        portfolio = self.broker.getvalue()
        risk_amt  = portfolio * self.params.risk_pct
        size      = max(1, int(risk_amt / sl_dist))

        if signal == 2:  # UP → long
            self.sl_price = price - sl_dist
            self.tp_price = price + tp_dist
            self.order = self.buy(size=size)
            self.log(f"LONG  size={size} sl={self.sl_price:.4f} tp={self.tp_price:.4f}")
        elif signal == 0:  # DOWN → short
            self.sl_price = price + sl_dist
            self.tp_price = price - tp_dist
            self.order = self.sell(size=size)
            self.log(f"SHORT size={size} sl={self.sl_price:.4f} tp={self.tp_price:.4f}")


# ─── walk-forward runner ─────────────────────────────────────────────────────

class WalkForwardRunner:
    """
    Executes walk-forward validation of the LSTM strategy.

    Parameters
    ──────────
    symbol        : trading symbol (used for logging only)
    ohlcv_df      : full OHLCV DataFrame (4h bars recommended)
    train_periods : number of bars in the training window
    test_periods  : number of bars in each out-of-sample test window
    n_folds       : number of walk-forward folds
    initial_cash  : virtual account balance for Backtrader
    commission    : broker commission per trade (fraction, e.g. 0.0002)
    """

    def __init__(
        self,
        symbol:         str,
        ohlcv_df:       pd.DataFrame,
        train_periods:  int   = 1512,   # 252 trading days × 6 bars/day
        test_periods:   int   =  378,   # 63 days × 6 bars/day
        n_folds:        int   =    4,
        initial_cash:   float = 10_000.0,
        commission:     float = 0.0002,
        min_confidence: float = 0.65,
        printlog:       bool  = False,
    ) -> None:
        if not BT_AVAILABLE:
            raise ImportError("backtrader is required — pip install backtrader")

        self.symbol         = symbol
        self.df             = ohlcv_df.copy()
        self.train_periods  = train_periods
        self.test_periods   = test_periods
        self.n_folds        = n_folds
        self.initial_cash   = initial_cash
        self.commission     = commission
        self.min_confidence = min_confidence
        self.printlog       = printlog

    # ── private helpers ──────────────────────────────────────────────────────

    def _generate_signals(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
        """
        Train the LSTM on train_df and generate predictions for test_df.
        Returns a DataFrame indexed like test_df with signal_class + confidence + atr.
        """
        from features.indicators import (
            compute_features, create_sequences,
            normalize_features, get_feature_columns,
        )
        from models.lstm_model import build_lstm_model, PricePredictor
        from models.lstm_model import train_with_cross_validation
        from config.settings import trading_cfg, model_cfg
        import dataclasses

        feat_cols = get_feature_columns()
        seq_len   = trading_cfg.sequence_length

        # Compute features for train slice
        ftrain = compute_features(train_df).dropna()
        if len(ftrain) < seq_len + 50:
            logger.warning("Insufficient training data — skipping fold")
            return pd.DataFrame()

        X_tr, scaler = normalize_features(ftrain, feat_cols)
        y_tr = ftrain["target"].values.astype(int)
        X_seq, y_seq = create_sequences(X_tr, y_tr, seq_length=seq_len)
        if len(X_seq) < 50:
            logger.warning("Insufficient sequences — skipping fold")
            return pd.DataFrame()

        # Fast training config (fewer splits/epochs for walk-forward speed)
        fast_cfg = dataclasses.replace(model_cfg, n_splits=2, epochs=20)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            best_model, _ = train_with_cross_validation(X_seq, y_seq, fast_cfg, X_seq.shape[2])

        predictor = PricePredictor(
            model=best_model, scaler=scaler,
            feature_cols=feat_cols, seq_length=seq_len,
        )

        # Compute features on the combined tail+test window
        combo  = pd.concat([train_df.tail(seq_len * 2), test_df])
        fcombo = compute_features(combo).dropna()
        X_all, _ = normalize_features(fcombo, feat_cols, scaler=scaler)

        offset  = len(fcombo) - len(test_df)
        records = []
        for i in range(offset, len(X_all)):
            if i < seq_len:
                continue
            seq = X_all[i - seq_len : i]
            cls, conf, label = predictor.predict(seq)
            atr_val = float(fcombo["atr_14"].iloc[i]) if "atr_14" in fcombo.columns else 0.0
            records.append({"signal_class": cls, "confidence": conf, "atr": atr_val})

        # Align to test_df index (trim/pad if needed)
        idx = test_df.index[-len(records):]
        signals_df = pd.DataFrame(records[-len(idx):], index=idx)
        return signals_df

    def _run_fold(
        self,
        fold_idx:   int,
        train_df:   pd.DataFrame,
        test_df:    pd.DataFrame,
        signals_df: pd.DataFrame,
    ) -> FoldResult:
        """Run one Backtrader cerebro on the test slice with pre-computed signals."""
        cerebro = bt.Cerebro()
        cerebro.adddata(_make_bt_feed(test_df))
        cerebro.broker.setcash(self.initial_cash)
        cerebro.broker.setcommission(commission=self.commission)
        cerebro.addstrategy(
            LSTMStrategy,
            signals_df    = signals_df,
            min_conf      = self.min_confidence,
            printlog      = self.printlog,
        )
        cerebro.addanalyzer(bt.analyzers.TradeAnalyzer,  _name="trades")
        cerebro.addanalyzer(bt.analyzers.DrawDown,       _name="dd")
        cerebro.addanalyzer(bt.analyzers.SharpeRatio,    _name="sharpe",
                            riskfreerate=0.02, annualize=True)

        results       = cerebro.run()
        strat         = results[0]
        start_val     = self.initial_cash
        end_val       = cerebro.broker.getvalue()

        # Analyzers
        trade_stats   = strat.analyzers.trades.get_analysis()
        dd_stats      = strat.analyzers.dd.get_analysis()
        sharpe_stats  = strat.analyzers.sharpe.get_analysis()

        n_trades      = int(trade_stats.get("total", {}).get("total", 0))
        won           = int(trade_stats.get("won",   {}).get("total", 0))
        win_rate      = won / n_trades if n_trades else 0.0

        gross_won     = float(trade_stats.get("won",  {}).get("pnl", {}).get("total", 0))
        gross_lost    = abs(float(trade_stats.get("lost", {}).get("pnl", {}).get("total", 0)))
        profit_factor = gross_won / gross_lost if gross_lost > 0 else float("inf")

        max_dd        = float(dd_stats.get("max", {}).get("drawdown", 0)) / 100.0
        sharpe        = float(sharpe_stats.get("sharperatio") or 0.0)

        result = FoldResult(
            fold          = fold_idx,
            train_start   = train_df.index[0],
            train_end     = train_df.index[-1],
            test_start    = test_df.index[0],
            test_end      = test_df.index[-1],
            n_trades      = n_trades,
            win_rate      = win_rate,
            net_pnl       = end_val - start_val,
            max_drawdown  = max_dd,
            sharpe        = sharpe,
            profit_factor = profit_factor,
        )
        logger.info(
            "Fold %d | trades=%d win=%.0f%% pnl=%+.2f sharpe=%.2f",
            fold_idx, n_trades, win_rate * 100, result.net_pnl, sharpe,
        )
        return result

    # ── public ───────────────────────────────────────────────────────────────

    def run(self) -> BacktestReport:
        """Execute all walk-forward folds and return aggregated report."""
        report = BacktestReport(symbol=self.symbol)
        total  = len(self.df)
        needed = self.train_periods + self.n_folds * self.test_periods

        if total < needed:
            logger.error(
                "Insufficient data: need %d bars, have %d for %d folds",
                needed, total, self.n_folds,
            )
            return report

        for fold in range(self.n_folds):
            test_end_idx   = total - (self.n_folds - fold - 1) * self.test_periods
            test_start_idx = test_end_idx - self.test_periods
            train_start_idx = max(0, test_start_idx - self.train_periods)

            train_df = self.df.iloc[train_start_idx : test_start_idx].copy()
            test_df  = self.df.iloc[test_start_idx  : test_end_idx  ].copy()

            logger.info(
                "Fold %d | train %s→%s | test %s→%s",
                fold + 1,
                train_df.index[0].date(), train_df.index[-1].date(),
                test_df.index[0].date(),  test_df.index[-1].date(),
            )

            signals_df = self._generate_signals(train_df, test_df)
            if signals_df.empty:
                logger.warning("Fold %d skipped — no signals generated", fold + 1)
                continue

            fold_result = self._run_fold(fold + 1, train_df, test_df, signals_df)
            report.folds.append(fold_result)

        logger.info("\n%s", report.summary())
        return report
