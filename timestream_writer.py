"""
aws/timestream_writer.py
────────────────────────────────────────────────────────────────────────────
Persists OHLCV candles and live tick prices to AWS Timestream.

Table layout
────────────
  Database : xtb_trading        (from AWSConfig)
  Tables   : ohlcv_data         – historical + aggregated candles
             tick_data          – raw bid/ask ticks
             trade_events       – open / modify / close actions
             model_predictions  – signal + confidence per symbol

Dimensions (Timestream "dimensions" are low-cardinality string tags):
  symbol, timeframe, source

Measures (numeric payload):
  open, high, low, close, volume, atr, rsi, signal_class, confidence …

Usage
─────
    writer = TimestreamWriter()
    await writer.write_candle("NVDA.US", "1h", df_row)
    await writer.write_tick("NVDA.US", bid=450.10, ask=450.12)
    await writer.write_prediction("NVDA.US", signal=2, confidence=0.71)
    await writer.write_trade_event("NVDA.US", "OPEN", order_id=12345, price=450.11)
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

import boto3
from botocore.exceptions import ClientError

from config.settings import aws_cfg as aws_config

logger = logging.getLogger(__name__)

# ─── helpers ────────────────────────────────────────────────────────────────

def _ms() -> str:
    """Current epoch time in milliseconds as string."""
    return str(int(time.time() * 1_000))


def _dim(name: str, value: str) -> dict:
    return {"Name": name, "Value": value}


def _measure(name: str, value: float, vtype: str = "DOUBLE") -> dict:
    return {"Name": name, "Value": str(round(value, 8)), "Type": vtype}


# ─── writer ─────────────────────────────────────────────────────────────────

class TimestreamWriter:
    """
    Async-friendly wrapper around the Timestream write client.

    All public methods are coroutines that offload the blocking boto3 call
    to a thread-pool executor so the main asyncio loop is never blocked.
    """

    def __init__(self) -> None:
        self._client = boto3.client(
            "timestream-write",
            region_name=aws_config.region,
        )
        self._db = aws_config.timestream_database
        self._loop = asyncio.get_event_loop()

    # ── internal ────────────────────────────────────────────────────────────

    def _write_sync(self, table: str, records: list[dict]) -> None:
        """Blocking write — called from executor."""
        try:
            self._client.write_records(
                DatabaseName=self._db,
                TableName=table,
                Records=records,
                CommonAttributes={},
            )
        except self._client.exceptions.RejectedRecordsException as exc:
            rejected = exc.response["RejectedRecords"]
            logger.warning("Timestream rejected %d record(s): %s", len(rejected), rejected)
        except ClientError as exc:
            logger.error("Timestream write error: %s", exc)
            raise

    async def _write(self, table: str, records: list[dict]) -> None:
        await self._loop.run_in_executor(None, self._write_sync, table, records)

    # ── public API ──────────────────────────────────────────────────────────

    async def write_candle(
        self,
        symbol: str,
        timeframe: str,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        timestamp_ms: int | None = None,
    ) -> None:
        """Persist one OHLCV candle."""
        ts = str(timestamp_ms) if timestamp_ms else _ms()
        records = [
            {
                "Time": ts,
                "TimeUnit": "MILLISECONDS",
                "Dimensions": [
                    _dim("symbol", symbol),
                    _dim("timeframe", timeframe),
                    _dim("source", "xapi"),
                ],
                "MeasureName": "ohlcv",
                "MeasureValueType": "MULTI",
                "MeasureValues": [
                    _measure("open", open_),
                    _measure("high", high),
                    _measure("low", low),
                    _measure("close", close),
                    _measure("volume", volume),
                ],
            }
        ]
        await self._write(aws_config.timestream_table, records)
        logger.debug("Wrote candle %s %s close=%.4f", symbol, timeframe, close)

    async def write_candles_batch(
        self,
        symbol: str,
        timeframe: str,
        rows: list[dict],
    ) -> None:
        """
        Bulk-write a list of OHLCV row dicts.

        Each dict must have keys: timestamp_ms, open, high, low, close, volume.
        Timestream accepts max 100 records per request — batches automatically.
        """
        records = [
            {
                "Time": str(int(row["timestamp_ms"])),
                "TimeUnit": "MILLISECONDS",
                "Dimensions": [
                    _dim("symbol", symbol),
                    _dim("timeframe", timeframe),
                    _dim("source", "xapi"),
                ],
                "MeasureName": "ohlcv",
                "MeasureValueType": "MULTI",
                "MeasureValues": [
                    _measure("open",   row["open"]),
                    _measure("high",   row["high"]),
                    _measure("low",    row["low"]),
                    _measure("close",  row["close"]),
                    _measure("volume", row["volume"]),
                ],
            }
            for row in rows
        ]
        # Chunk into batches of 100 (Timestream limit)
        for i in range(0, len(records), 100):
            await self._write(aws_config.timestream_table, records[i : i + 100])
        logger.info("Wrote %d candles for %s %s", len(rows), symbol, timeframe)

    async def write_tick(
        self,
        symbol: str,
        bid: float,
        ask: float,
    ) -> None:
        """Persist a live bid/ask tick."""
        mid = (bid + ask) / 2.0
        spread = ask - bid
        records = [
            {
                "Time": _ms(),
                "TimeUnit": "MILLISECONDS",
                "Dimensions": [_dim("symbol", symbol), _dim("source", "stream")],
                "MeasureName": "tick",
                "MeasureValueType": "MULTI",
                "MeasureValues": [
                    _measure("bid",    bid),
                    _measure("ask",    ask),
                    _measure("mid",    mid),
                    _measure("spread", spread),
                ],
            }
        ]
        await self._write("tick_data", records)

    async def write_prediction(
        self,
        symbol: str,
        signal_class: int,
        confidence: float,
        probabilities: list[float] | None = None,
    ) -> None:
        """
        Persist a model prediction.

        signal_class : 0=DOWN  1=NEUTRAL  2=UP
        confidence   : max probability (0–1)
        probabilities: [p_down, p_neutral, p_up]
        """
        measures: list[dict] = [
            _measure("signal_class", float(signal_class)),
            _measure("confidence",   confidence),
        ]
        if probabilities and len(probabilities) == 3:
            measures += [
                _measure("prob_down",    probabilities[0]),
                _measure("prob_neutral", probabilities[1]),
                _measure("prob_up",      probabilities[2]),
            ]

        records = [
            {
                "Time": _ms(),
                "TimeUnit": "MILLISECONDS",
                "Dimensions": [_dim("symbol", symbol), _dim("source", "lstm")],
                "MeasureName": "prediction",
                "MeasureValueType": "MULTI",
                "MeasureValues": measures,
            }
        ]
        await self._write("model_predictions", records)
        logger.debug(
            "Wrote prediction %s class=%d conf=%.2f", symbol, signal_class, confidence
        )

    async def write_trade_event(
        self,
        symbol: str,
        event_type: str,
        order_id: int,
        price: float,
        sl: float = 0.0,
        tp: float = 0.0,
        volume: float = 0.0,
        pnl: float = 0.0,
    ) -> None:
        """
        Persist a trade lifecycle event.

        event_type: "OPEN" | "MODIFY_SL" | "CLOSE"
        """
        records = [
            {
                "Time": _ms(),
                "TimeUnit": "MILLISECONDS",
                "Dimensions": [
                    _dim("symbol",     symbol),
                    _dim("event_type", event_type),
                    _dim("order_id",   str(order_id)),
                ],
                "MeasureName": "trade_event",
                "MeasureValueType": "MULTI",
                "MeasureValues": [
                    _measure("price",  price),
                    _measure("sl",     sl),
                    _measure("tp",     tp),
                    _measure("volume", volume),
                    _measure("pnl",    pnl),
                ],
            }
        ]
        await self._write("trade_events", records)
        logger.info(
            "Trade event %s %s order=%d price=%.4f pnl=%.2f",
            event_type, symbol, order_id, price, pnl,
        )

    # ── infrastructure helpers ───────────────────────────────────────────────

    def ensure_tables(self) -> None:
        """
        Create Timestream database + tables if they don't exist.
        Call once at startup (blocking is fine at init time).
        """
        ts = boto3.client("timestream-write", region_name=aws_config.region)

        # Database
        try:
            ts.create_database(DatabaseName=self._db)
            logger.info("Created Timestream database: %s", self._db)
        except ts.exceptions.ConflictException:
            pass

        table_configs = {
            aws_config.timestream_table: (7, 365),   # ohlcv_data
            "tick_data":                  (1,  30),
            "model_predictions":          (7, 180),
            "trade_events":               (7, 730),
        }

        for table_name, (memory_hours, mag_days) in table_configs.items():
            try:
                ts.create_table(
                    DatabaseName=self._db,
                    TableName=table_name,
                    RetentionProperties={
                        "MemoryStoreRetentionPeriodInHours": memory_hours,
                        "MagneticStoreRetentionPeriodInDays": mag_days,
                    },
                )
                logger.info("Created Timestream table: %s", table_name)
            except ts.exceptions.ConflictException:
                pass
