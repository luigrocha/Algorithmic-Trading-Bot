"""
aws/lambda_alert.py
────────────────────────────────────────────────────────────────────────────
AWS Lambda handler — publishes structured trading alerts via SNS.

Deploy this file as the Lambda function code.  The function is triggered
by the trading engine calling `AlertPublisher.send(...)` which invokes
the Lambda synchronously (or publishes to an SQS queue that triggers it).

Alternatively, run AlertPublisher standalone from within the ECS container
to publish directly to SNS without a Lambda hop.

Environment variables (set in Lambda console or via Terraform/CDK):
  SNS_ALERT_ARN   – target SNS topic ARN
  ALERT_LEVEL     – minimum severity to publish: DEBUG | INFO | WARNING | CRITICAL
  ENV             – "demo" | "live"
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

SNS_ARN   = os.environ.get("SNS_ALERT_ARN", "")
MIN_LEVEL = os.environ.get("ALERT_LEVEL", "INFO").upper()
ENV       = os.environ.get("ENV", "demo")


# ─── alert model ────────────────────────────────────────────────────────────

class AlertLevel(str, Enum):
    DEBUG    = "DEBUG"
    INFO     = "INFO"
    WARNING  = "WARNING"
    CRITICAL = "CRITICAL"

    def numeric(self) -> int:
        return {"DEBUG": 0, "INFO": 1, "WARNING": 2, "CRITICAL": 3}[self.value]


@dataclass
class TradingAlert:
    level:       str          # AlertLevel value
    event:       str          # e.g. "SIGNAL_FIRED", "ORDER_OPENED", "DRAWDOWN_LIMIT"
    symbol:      str
    message:     str
    data:        dict         # arbitrary extra payload
    timestamp:   float = 0.0
    environment: str   = "demo"

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = time.time()
        if not self.environment:
            self.environment = ENV

    def to_sns_message(self) -> str:
        return json.dumps(asdict(self), default=str)

    def subject(self) -> str:
        return f"[XTB-{self.environment.upper()}] {self.level} — {self.event} {self.symbol}"


# ─── Lambda entry point ──────────────────────────────────────────────────────

def handler(event: dict, context: Any) -> dict:
    """
    Lambda handler.  Accepts two invocation shapes:

    1. Direct JSON payload (sync Invoke from ECS):
       { "level": "INFO", "event": "ORDER_OPENED", "symbol": "NVDA.US", ... }

    2. SQS-triggered batch (Records list):
       { "Records": [ { "body": "<json>" }, ... ] }
    """
    sns = boto3.client("sns")

    alerts: list[dict] = []

    if "Records" in event:
        for record in event["Records"]:
            try:
                alerts.append(json.loads(record["body"]))
            except (KeyError, json.JSONDecodeError) as exc:
                logger.error("Bad SQS record: %s", exc)
    else:
        alerts.append(event)

    published = 0
    for payload in alerts:
        try:
            alert = TradingAlert(**payload)
        except TypeError as exc:
            logger.error("Invalid alert payload: %s — %s", payload, exc)
            continue

        level_order = AlertLevel[alert.level].numeric() if alert.level in AlertLevel.__members__ else 0
        min_order   = AlertLevel[MIN_LEVEL].numeric()   if MIN_LEVEL in AlertLevel.__members__   else 0

        if level_order < min_order:
            logger.debug("Suppressed alert below threshold: %s", alert.event)
            continue

        if not SNS_ARN:
            logger.warning("SNS_ALERT_ARN not set — alert not published: %s", alert.event)
            continue

        try:
            sns.publish(
                TopicArn=SNS_ARN,
                Message=alert.to_sns_message(),
                Subject=alert.subject(),
                MessageAttributes={
                    "level":  {"DataType": "String", "StringValue": alert.level},
                    "symbol": {"DataType": "String", "StringValue": alert.symbol},
                    "env":    {"DataType": "String", "StringValue": alert.environment},
                },
            )
            published += 1
            logger.info("Published alert: %s %s", alert.event, alert.symbol)
        except ClientError as exc:
            logger.error("SNS publish failed: %s", exc)

    return {"statusCode": 200, "published": published}


# ─── publisher client (used by ECS trading engine) ──────────────────────────

class AlertPublisher:
    """
    Used inside the ECS trading engine to send alerts.

    Two modes:
      - direct SNS (default) : publishes straight to the topic
      - lambda invoke         : triggers the Lambda for extra processing
    """

    EVENTS = {
        "SIGNAL_FIRED":     AlertLevel.INFO,
        "ORDER_OPENED":     AlertLevel.INFO,
        "ORDER_CLOSED":     AlertLevel.INFO,
        "TRAILING_UPDATED": AlertLevel.DEBUG,
        "DRAWDOWN_LIMIT":   AlertLevel.CRITICAL,
        "DAILY_LIMIT":      AlertLevel.CRITICAL,
        "WS_DISCONNECT":    AlertLevel.WARNING,
        "WS_RECONNECT":     AlertLevel.INFO,
        "MODEL_RETRAINED":  AlertLevel.INFO,
        "ENGINE_START":     AlertLevel.INFO,
        "ENGINE_STOP":      AlertLevel.WARNING,
    }

    def __init__(self, use_lambda: bool = False, lambda_arn: str = "") -> None:
        self._sns          = boto3.client("sns")
        self._lambda       = boto3.client("lambda") if use_lambda else None
        self._lambda_arn   = lambda_arn
        self._use_lambda   = use_lambda and bool(lambda_arn)

    def send(
        self,
        event: str,
        symbol: str,
        message: str,
        data: dict | None = None,
        level: AlertLevel | None = None,
    ) -> None:
        """Fire-and-forget alert (blocking — runs in a thread if needed)."""
        if level is None:
            level = self.EVENTS.get(event, AlertLevel.INFO)

        alert = TradingAlert(
            level       = level.value,
            event       = event,
            symbol      = symbol,
            message     = message,
            data        = data or {},
            environment = ENV,
        )

        if self._use_lambda:
            self._invoke_lambda(alert)
        else:
            self._publish_sns(alert)

    def _publish_sns(self, alert: TradingAlert) -> None:
        if not SNS_ARN:
            logger.debug("SNS_ALERT_ARN not configured — skipping alert")
            return
        try:
            self._sns.publish(
                TopicArn=SNS_ARN,
                Message=alert.to_sns_message(),
                Subject=alert.subject(),
            )
        except ClientError as exc:
            logger.error("SNS direct publish failed: %s", exc)

    def _invoke_lambda(self, alert: TradingAlert) -> None:
        try:
            self._lambda.invoke(
                FunctionName   = self._lambda_arn,
                InvocationType = "Event",           # async — no response wait
                Payload        = alert.to_sns_message().encode(),
            )
        except ClientError as exc:
            logger.error("Lambda invoke failed: %s", exc)

    # ── convenience shortcuts ───────────────────────────────────────────────

    def signal(self, symbol: str, direction: str, confidence: float, price: float) -> None:
        self.send(
            "SIGNAL_FIRED", symbol,
            f"{direction} signal at {price:.4f} (conf={confidence:.0%})",
            {"direction": direction, "confidence": confidence, "price": price},
        )

    def order_opened(self, symbol: str, direction: str, entry: float, sl: float, tp: float, lots: float) -> None:
        self.send(
            "ORDER_OPENED", symbol,
            f"Opened {direction} {lots:.2f} lots at {entry:.4f} | SL={sl:.4f} TP={tp:.4f}",
            {"direction": direction, "entry": entry, "sl": sl, "tp": tp, "lots": lots},
        )

    def order_closed(self, symbol: str, pnl: float, reason: str) -> None:
        emoji = "+" if pnl >= 0 else ""
        self.send(
            "ORDER_CLOSED", symbol,
            f"Closed — PnL {emoji}{pnl:.2f} USD | reason: {reason}",
            {"pnl": pnl, "reason": reason},
            level=AlertLevel.INFO if pnl >= 0 else AlertLevel.WARNING,
        )

    def drawdown_limit(self, symbol: str, daily_dd: float, max_dd: float) -> None:
        self.send(
            "DRAWDOWN_LIMIT", symbol,
            f"Daily drawdown {daily_dd:.1%} exceeded limit {max_dd:.1%} — engine paused",
            {"daily_drawdown": daily_dd, "max_drawdown": max_dd},
            level=AlertLevel.CRITICAL,
        )

    def ws_event(self, connected: bool, attempt: int = 0) -> None:
        if connected:
            self.send("WS_RECONNECT", "SYSTEM", f"WebSocket reconnected (attempt {attempt})")
        else:
            self.send("WS_DISCONNECT", "SYSTEM", "WebSocket disconnected — retrying")
