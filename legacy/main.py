"""
main.py
=======
XTB Algorithmic Trading Engine — Main Orchestrator

Startup sequence
----------------
1.  Connect to XTB xAPI command WebSocket
2.  Authenticate and retrieve streaming session ID
3.  Sync account balance → initialise RiskManager
4.  Fetch 1-year of historical OHLCV for each symbol & timeframe
5.  Compute features and train (or load) LSTM model per symbol
6.  Open streaming WebSocket; subscribe to tick prices + trades
7.  Enter the live event loop (tick handler → signal → order)

Run
---
    python main.py

    Environment variables required in .env:
        XTB_USER_ID, XTB_PASSWORD, XTB_ACCOUNT_TYPE
"""

import asyncio
import logging
import os
import pathlib
import signal
import sys
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import aws_cfg, model_cfg, risk_cfg, trading_cfg, xtb_cfg
from connection.xtb_client import XAPIError, XTBWebSocketClient
from execution.order_manager import OrderManager
from features.indicators import (
    compute_features,
    create_sequences,
    get_feature_columns,
    normalize_features,
)
from models.lstm_model import PricePredictor, train_with_cross_validation
from risk.risk_manager import Direction, RiskManager
from aws.timestream_writer import TimestreamWriter
from aws.lambda_alert import AlertPublisher

HEARTBEAT_FILE = pathlib.Path("/tmp/algotrader.heartbeat")

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("trading_engine.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("Engine")


# ---------------------------------------------------------------------------
# Trading engine
# ---------------------------------------------------------------------------

class TradingEngine:
    """
    Top-level orchestrator.

    One instance per process; all state is contained here.
    """

    def __init__(self) -> None:
        self.client       = XTBWebSocketClient(xtb_cfg.ws_url, xtb_cfg.stream_url)
        self.risk_mgr:     Optional[RiskManager]   = None
        self.order_mgr:    Optional[OrderManager]  = None
        self.predictors:   Dict[str, PricePredictor] = {}
        self.ohlcv:        Dict[str, Dict[int, pd.DataFrame]] = {}   # symbol → tf → df
        self.latest_prices: Dict[str, float] = {}
        self.feature_cols  = get_feature_columns()
        self._running      = False
        # AWS integrations
        self.ts_writer  = TimestreamWriter()
        self.alerter    = AlertPublisher()
        self.ts_writer.ensure_tables()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    async def initialise(self) -> None:
        logger.info("══════════════════════════════════════════════════")
        logger.info("  XTB Algorithmic Trading Engine  —  Starting up")
        logger.info("══════════════════════════════════════════════════")

        # Step 1 — Connect and authenticate
        await self.client.connect()
        await self.client.login(xtb_cfg.user_id, xtb_cfg.password)

        # Step 2 — Account info → RiskManager
        acct     = await self.client.get_account_info()
        balance  = acct.get("balance", 10_000.0)
        currency = acct.get("currency", "USD")
        logger.info(f"Account: {balance:.2f} {currency}")

        self.risk_mgr  = RiskManager(risk_cfg, balance)
        self.order_mgr = OrderManager(self.client, self.risk_mgr)

        # Step 3 — Historical OHLCV
        for symbol in trading_cfg.symbols:
            self.ohlcv[symbol] = {}
            for tf in trading_cfg.timeframes:
                df = await self._fetch_ohlcv(symbol, tf)
                if not df.empty:
                    self.ohlcv[symbol][tf] = df
                    logger.info(f"  {symbol} {tf}m — {len(df)} candles loaded")

        # Step 4 — ML models
        for symbol in trading_cfg.symbols:
            predictor = await self._get_predictor(symbol)
            if predictor:
                self.predictors[symbol] = predictor

        # Step 5 — Streaming subscriptions
        await self.client.connect_stream()
        for symbol in trading_cfg.symbols:
            await self.client.subscribe_tick_prices(symbol, min_arrival_time=500)
        await self.client.subscribe_trades()

        logger.info("Initialisation complete — entering live loop")
        self.alerter.send("ENGINE_START", "SYSTEM", "Trading engine started successfully")

    # ------------------------------------------------------------------
    # Historical data
    # ------------------------------------------------------------------

    async def _fetch_ohlcv(self, symbol: str, period: int) -> pd.DataFrame:
        """Fetch up to 1 year of historical OHLCV and return a DataFrame."""
        start_ms = int(
            (datetime.now(timezone.utc) - timedelta(days=365)).timestamp() * 1000
        )
        try:
            resp    = await self.client.get_chart_last(symbol, period, start_ms)
            rd      = resp.get("returnData", {})
            candles = rd.get("rateInfos", [])
            if not candles:
                return pd.DataFrame()

            digits = rd.get("digits", 2)
            factor = 10 ** (-digits)

            rows = []
            for c in candles:
                o = c["open"] * factor
                rows.append({
                    "timestamp": pd.Timestamp(c["ctm"], unit="ms", tz="UTC"),
                    "open":      o,
                    "high":      (o + c["high"])  * factor,   # xAPI: high/low/close are deltas
                    "low":       (o + c["low"])   * factor,
                    "close":     (o + c["close"]) * factor,
                    "volume":    float(c.get("vol", 0)),
                })

            df = pd.DataFrame(rows).set_index("timestamp").sort_index()
            return df

        except XAPIError as exc:
            logger.error(f"OHLCV fetch failed — {symbol} {period}m: {exc}")
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # Model management
    # ------------------------------------------------------------------

    async def _get_predictor(self, symbol: str) -> Optional[PricePredictor]:
        """Load a saved model or train a new one."""
        model_dir = os.path.join("models", "saved", symbol.replace(".", "_"))

        if os.path.exists(os.path.join(model_dir, "lstm_model.keras")):
            logger.info(f"Loading model for {symbol} ← {model_dir}")
            return PricePredictor.load(model_dir, self.feature_cols, trading_cfg.sequence_length)

        return await self._train_predictor(symbol, model_dir)

    async def _train_predictor(
        self, symbol: str, save_dir: str
    ) -> Optional[PricePredictor]:
        """Feature-engineer and train a new model for one symbol."""
        logger.info(f"Training new model for {symbol}…")

        df_raw = self.ohlcv.get(symbol, {}).get(trading_cfg.primary_timeframe)
        if df_raw is None or len(df_raw) < trading_cfg.min_candles_train:
            logger.warning(f"  Insufficient data for {symbol} — skipping model")
            return None

        df_feat = compute_features(df_raw)
        X_raw, scaler = normalize_features(df_feat, self.feature_cols)
        y             = df_feat["target"].values
        X_seq, y_seq  = create_sequences(X_raw, y, trading_cfg.sequence_length)

        if len(X_seq) < 150:
            logger.warning(f"  Too few sequences for {symbol} ({len(X_seq)}) — skipping")
            return None

        best_model, metrics = train_with_cross_validation(
            X_seq, y_seq, model_cfg, len(self.feature_cols)
        )
        predictor = PricePredictor(
            best_model, scaler, self.feature_cols, trading_cfg.sequence_length
        )
        predictor.save(save_dir)
        logger.info(
            f"  Model saved for {symbol} — "
            f"CV avg_acc={metrics['avg_accuracy']:.4f}"
        )
        return predictor

    # ------------------------------------------------------------------
    # Tick handler
    # ------------------------------------------------------------------

    async def _on_tick(self, message: Dict) -> None:
        """
        Called for every message from the streaming WebSocket.

        Handles:
          - tickPrices  → update prices, check trailing stops, check signals
          - trade       → log broker confirmations
        """
        cmd = message.get("command")

        if cmd == "tickPrices":
            data   = message.get("data", {})
            symbol = data.get("symbol")
            bid    = data.get("bid", 0.0)
            ask    = data.get("ask", 0.0)
            if not symbol or not bid:
                return

            self.latest_prices[symbol] = (bid + ask) / 2
            # Persist tick to Timestream (fire-and-forget)
            asyncio.create_task(self.ts_writer.write_tick(symbol, bid, ask))
            await self.order_mgr.monitor_positions(self.latest_prices)
            await self._evaluate_signal(symbol)
            # Heartbeat for ECS health check
            HEARTBEAT_FILE.touch()

        elif cmd == "trade":
            logger.debug(f"Trade event: {message.get('data', {})}")

    async def _evaluate_signal(self, symbol: str) -> None:
        """
        Run the ML predictor for *symbol* and open a position if confident.

        Filters applied before submitting:
        - Predictor must exist for the symbol
        - Prediction confidence ≥ min_confidence threshold
        - Signal is not NEUTRAL
        - No existing open position for this symbol
        """
        predictor = self.predictors.get(symbol)
        if predictor is None:
            return

        df_raw = self.ohlcv.get(symbol, {}).get(trading_cfg.primary_timeframe)
        if df_raw is None:
            return

        # Use a rolling window of recent candles; recompute features on the fly
        lookback  = trading_cfg.sequence_length + 120
        df_feat   = compute_features(df_raw.tail(lookback))
        if len(df_feat) < trading_cfg.sequence_length:
            return

        window  = df_feat[self.feature_cols].values[-trading_cfg.sequence_length:]
        cls_id, confidence, label = predictor.predict(window)

        # ── Confidence filter ─────────────────────────────────────────────
        if confidence < model_cfg.min_confidence:
            return

        # ── Neutral filter ────────────────────────────────────────────────
        if cls_id == 1:
            return

        # ── Existing-position filter ──────────────────────────────────────
        open_symbols = {
            pos.setup.symbol
            for pos in self.risk_mgr.open_positions.values()
        }
        if symbol in open_symbols:
            return

        direction = Direction.LONG if cls_id == 2 else Direction.SHORT
        atr       = float(df_feat["atr_14"].iloc[-1])
        price     = self.latest_prices.get(symbol, float(df_feat["close"].iloc[-1]))

        logger.info(
            f"SIGNAL  {symbol}  {label}  confidence={confidence:.1%}  "
            f"ATR={atr:.5f}  @ {price:.5f}"
        )

        # Persist prediction to Timestream
        asyncio.create_task(
            self.ts_writer.write_prediction(symbol, cls_id, confidence)
        )
        # Fire SNS alert
        self.alerter.signal(symbol, label, confidence, price)

        setup = self.risk_mgr.calculate_trade_setup(
            symbol=symbol,
            direction=direction,
            entry_price=price,
            atr=atr,
        )
        if setup:
            await self.order_mgr.open_position(setup)
            self.alerter.order_opened(
                symbol, label,
                setup.entry_price, setup.stop_loss,
                setup.take_profit, setup.position_size,
            )

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Start background tasks and block in the stream listener."""
        self._running = True

        # Keepalive ping task
        asyncio.create_task(self.client.keepalive(), name="keepalive")

        # Periodic account balance sync (every 60 s)
        asyncio.create_task(self._periodic_sync(), name="balance_sync")

        logger.info("Live stream started — waiting for ticks…")
        await self.client.listen_stream(self._on_tick)

    async def _periodic_sync(self) -> None:
        """Sync account balance and reset daily stats at midnight UTC."""
        last_date = datetime.now(timezone.utc).date()
        while self._running:
            await asyncio.sleep(60)
            try:
                await self.order_mgr.sync_account()
                today = datetime.now(timezone.utc).date()
                if today != last_date:
                    self.risk_mgr.reset_daily_stats()
                    last_date = today
            except Exception as exc:
                logger.warning(f"Periodic sync failed: {exc}")

    # ------------------------------------------------------------------
    # Graceful shutdown
    # ------------------------------------------------------------------

    async def shutdown(self) -> None:
        logger.info("Shutdown signal received — stopping engine…")
        self._running = False
        await self.client.disconnect()
        self.alerter.send("ENGINE_STOP", "SYSTEM", "Trading engine stopped")
        logger.info("Engine stopped cleanly.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main() -> None:
    engine = TradingEngine()
    loop   = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: asyncio.create_task(engine.shutdown()))

    try:
        await engine.initialise()
        await engine.run()
    except Exception as exc:
        logger.critical(f"Fatal error: {exc}", exc_info=True)
        await engine.shutdown()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
