"""Línea de comandos de la fase 0.

  xtb-signals backfill --root data --years 5
  xtb-signals demo-signal --asset NVDA.US --side BUY --price 180 --atr 2.5 --capital 10000
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

from .brokers import SignalOnlyBroker
from .config import load_config
from .data import ParquetStore, check_bars, resample_bars
from .data.resample import regular_session
from .models import Side, Signal
from .notify import ConsoleNotifier, TelegramNotifier
from .risk import RiskRejected, build_ticket

log = logging.getLogger("xtb_signals")


def backfill(args, provider=None) -> int:
    assets, _ = load_config(args.config)
    if provider is None:
        from .data.providers import AlpacaProvider
        provider = AlpacaProvider(feed=args.feed)
    store = ParquetStore(args.root)
    end = datetime.now(timezone.utc) - timedelta(minutes=20)   # el plan gratuito no da los últimos 15 min
    status = 0
    names = args.assets or list(assets)
    for name in names:
        spec = assets[name]
        last = store.last_timestamp(name, "15m")
        start = (last + pd.Timedelta("15min")).to_pydatetime() if last is not None else end - timedelta(days=365 * args.years)
        log.info("%s (%s): 15m desde %s", name, spec.data_symbol, start.date())
        chunk_start = start
        while chunk_start < end:
            chunk_end = min(chunk_start + timedelta(days=180), end)
            bars = provider.fetch_bars(spec.data_symbol, "15m", chunk_start, chunk_end)
            report = check_bars(bars)
            if not report.ok:
                log.warning("%s %s..%s: %s", name, chunk_start.date(), chunk_end.date(), "; ".join(report.issues))
            store.write(name, "15m", bars)
            chunk_start = chunk_end
        session = regular_session(store.read(name, "15m"))
        for tf in ("1h", "4h"):
            n = store.write(name, tf, resample_bars(session, tf))
            log.info("%s: %s escrito (%d velas en años tocados)", name, tf, n)
        final = check_bars(store.read(name, "15m"))
        print(f"{name}: {final.rows} velas 15m; calidad {'OK' if final.ok else 'con avisos: ' + '; '.join(final.issues)}")
        if final.duplicates or final.invalid_ohlc or final.non_positive:
            status = 1
    return status


def demo_signal(args) -> int:
    assets, risk = load_config(args.config)
    spec = assets[args.asset]
    signal = Signal(asset=args.asset, side=Side(args.side), price=args.price, atr=args.atr, timeframe=args.timeframe,
                    created_at=datetime.now(timezone.utc), probability=args.probability, rationale=args.rationale)
    try:
        ticket = build_ticket(signal, spec, capital=args.capital, risk=risk, risk_pct=args.risk_pct, xtb_price=args.xtb_price)
    except RiskRejected as exc:
        print(f"Señal rechazada por riesgo: {exc}", file=sys.stderr)
        return 2
    notifiers = [ConsoleNotifier()]
    if args.telegram:
        notifiers.append(TelegramNotifier())
    sub = SignalOnlyBroker(notifiers, args.journal).submit(ticket)
    return 0 if sub.status == "sent" else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="xtb-signals")
    p.add_argument("--config", default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("backfill", help="Descarga histórico de 15m y deriva 1h/4h")
    b.add_argument("--root", default="data", help="Ruta local o s3://bucket/prefijo")
    b.add_argument("--years", type=int, default=5)
    b.add_argument("--assets", nargs="*")
    b.add_argument("--feed", default="sip", choices=["sip", "iex"])

    d = sub.add_parser("demo-signal", help="Dimensiona y envía una señal de prueba")
    d.add_argument("--asset", required=True)
    d.add_argument("--side", required=True, choices=["BUY", "SELL"])
    d.add_argument("--price", type=float, required=True, help="Precio en la fuente de datos")
    d.add_argument("--atr", type=float, required=True)
    d.add_argument("--capital", type=float, required=True)
    d.add_argument("--xtb-price", type=float, default=None, help="Precio en xStation (obligatorio para US100)")
    d.add_argument("--risk-pct", type=float, default=None)
    d.add_argument("--timeframe", default="1h")
    d.add_argument("--probability", type=float, default=None)
    d.add_argument("--rationale", default="")
    d.add_argument("--journal", default="journal/signals.jsonl")
    d.add_argument("--telegram", action="store_true")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    return backfill(args) if args.cmd == "backfill" else demo_signal(args)


if __name__ == "__main__":
    sys.exit(main())
