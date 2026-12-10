"""Línea de comandos de la fase 0.

  xtb-signals backfill --root data --years 5
  xtb-signals demo-signal --asset NVDA.US --side BUY --price 180 --atr 2.5 --capital 10000
  xtb-signals synth --root data                     # datos sintéticos para probar sin claves
  xtb-signals backtest --root data --asset NVDA.US --walk-forward
  xtb-signals scan --root data --capital 10000 --telegram
  xtb-signals ml-backtest --root data --asset US100 --timeframe 4h      # fase 2: filtro LightGBM
  xtb-signals overlay --root data --asset NVDA.US                       # fase 2: timing sobre posición base
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from datetime import datetime, timedelta, timezone

import pandas as pd

from .brokers import SignalOnlyBroker
from .config import load_config, load_costs
from .data import ParquetStore, check_bars, resample_bars
from .data.resample import regular_session
from .models import Side, Signal
from .notify import ConsoleNotifier, TelegramNotifier
from .risk import RiskRejected, build_ticket

log = logging.getLogger("xtb_signals")


def backfill(args, provider=None) -> int:
    assets, _ = load_config(args.config)
    base_tf = getattr(args, "base_tf", "15m")
    if provider is None:
        if getattr(args, "provider", "alpaca") == "yahoo":
            from .data.providers import YahooProvider
            provider = YahooProvider()
        else:
            from .data.providers import AlpacaProvider
            provider = AlpacaProvider(feed=args.feed)
    store = ParquetStore(args.root)
    end = datetime.now(timezone.utc) - timedelta(minutes=20)   # el plan gratuito no da los últimos 15 min
    if base_tf == "1h":
        # Yahoo solo sirve 1h de los últimos ~730 días
        args.years = min(args.years, 1.99)
    status = 0
    names = args.assets or list(assets)
    for name in names:
        spec = assets[name]
        last = store.last_timestamp(name, base_tf)
        step = pd.Timedelta(base_tf.replace("m", "min"))
        start = (last + step).to_pydatetime() if last is not None else end - timedelta(days=365 * args.years)
        log.info("%s (%s): %s desde %s", name, spec.data_symbol, base_tf, start.date())
        chunk_start = start
        while chunk_start < end:
            chunk_end = min(chunk_start + timedelta(days=180), end)
            bars = provider.fetch_bars(spec.data_symbol, base_tf, chunk_start, chunk_end)
            report = check_bars(bars, freq=step)
            if not report.ok:
                log.warning("%s %s..%s: %s", name, chunk_start.date(), chunk_end.date(), "; ".join(report.issues))
            store.write(name, base_tf, bars)
            chunk_start = chunk_end
        session = regular_session(store.read(name, base_tf))
        for tf in ("1h", "4h"):
            if tf == base_tf:
                continue
            n = store.write(name, tf, resample_bars(session, tf))
            log.info("%s: %s escrito (%d velas en años tocados)", name, tf, n)
        final = check_bars(store.read(name, base_tf), freq=step)
        print(f"{name}: {final.rows} velas {base_tf}; calidad {'OK' if final.ok else 'con avisos: ' + '; '.join(final.issues)}")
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


def _load_frame(store: ParquetStore, asset: str, base_tf: str):
    from .strategy import prepare_frame

    base = store.read(asset, base_tf)
    if base.empty:
        raise SystemExit(f"No hay velas de {base_tf} para {asset} en el almacén. Ejecuta backfill o synth.")
    higher = store.read(asset, "4h")
    return prepare_frame(base, base_tf, None if higher.empty else higher, "4h")


def synth(args) -> int:
    from .data.synthetic import synthetic_session_bars

    assets, _ = load_config(args.config)
    store = ParquetStore(args.root)
    prices = {"US100": 300.0, "NVDA.US": 50.0, "GOOG.US": 90.0}
    for k, name in enumerate(args.assets or list(assets)):
        bars = synthetic_session_bars(days=args.days, price=prices.get(name, 100.0), seed=args.seed + k)
        store.write(name, "15m", bars)
        for tf in ("1h", "4h"):
            store.write(name, tf, resample_bars(bars, tf))
        print(f"{name}: {len(bars)} velas sintéticas de 15m")
    return 0


def _fmt_metrics(m: dict) -> str:
    keys = [("trades", "Operaciones", "{:d}"), ("win_rate", "Acierto", "{:.1%}"),
            ("profit_factor", "Profit factor", "{:.2f}"), ("expectancy_r", "Esperanza (R)", "{:+.2f}"),
            ("sharpe", "Sharpe", "{:.2f}"), ("max_drawdown", "Drawdown máx.", "{:.1%}"),
            ("total_return", "Rentabilidad", "{:+.1%}"), ("buy_hold_return", "Comprar y mantener", "{:+.1%}")]
    return "\n".join(f"  {label:<20}{fmt.format(m[k])}" for k, label, fmt in keys if k in m)


def backtest(args) -> int:
    from .backtest import compute_metrics, evaluate_criteria, run_backtest, walk_forward
    from .backtest.engine import CostModel
    from .strategy import BaselineParams, baseline_signals

    assets, risk = load_config(args.config)
    costs = load_costs(args.config).get(args.asset, CostModel())
    frame = _load_frame(ParquetStore(args.root), args.asset, args.timeframe)
    if args.walk_forward:
        wf = walk_forward(frame, train=args.train, test=args.test, holdout=args.holdout, risk=risk, costs=costs,
                          capital=args.capital)
        folds, oos = wf["folds"], wf["oos_trades"]
        print(f"{args.asset} {args.timeframe} · walk-forward: {len(folds)} bloques fuera de muestra "
              f"(hold-out reservado desde {wf['holdout_start']:%Y-%m-%d})")
        if not folds.empty:
            print(folds[["test_start", "trades", "win_rate", "profit_factor", "expectancy_r"]].to_string(index=False))
        if not oos.empty:
            wins, losses = oos.loc[oos.pnl > 0, "pnl"].sum(), -oos.loc[oos.pnl < 0, "pnl"].sum()
            print(f"  Total fuera de muestra: {len(oos)} operaciones, acierto {(oos.pnl > 0).mean():.1%}, "
                  f"PF {wins / losses if losses else float('inf'):.2f}, esperanza {oos.r_multiple.mean():+.2f} R")
        return 0
    params = BaselineParams()
    res = run_backtest(frame, baseline_signals(frame, params), risk, costs, args.capital)
    m = compute_metrics(res, frame["close"])
    crit = evaluate_criteria(m)
    print(f"{args.asset} {args.timeframe} · baseline · {frame.index[0]:%Y-%m-%d} a {frame.index[-1]:%Y-%m-%d}")
    print(_fmt_metrics(m))
    print("  Criterios para pasar a paper: " + ", ".join(f"{k} {'sí' if v else 'no'}" for k, v in crit.items()))
    if args.trades_csv:
        res.trades.to_csv(args.trades_csv, index=False)
    return 0


def ml_backtest(args) -> int:
    from .backtest.engine import CostModel
    from .ml import MLFilterParams, walk_forward_ml
    from .ml.filter import oos_equity_metrics

    assets, risk = load_config(args.config)
    costs = load_costs(args.config).get(args.asset, CostModel())
    frame = _load_frame(ParquetStore(args.root), args.asset, args.timeframe)
    wf = walk_forward_ml(frame, train=args.train, test=args.test, holdout=args.holdout, risk=risk, costs=costs,
                         capital=args.capital, params=MLFilterParams(horizon=args.horizon))
    folds = wf["folds"]
    print(f"{args.asset} {args.timeframe} · filtro LightGBM · {len(folds)} bloques, hold-out desde {wf['holdout_start']:%Y-%m-%d}")
    if not folds.empty:
        print(folds[["test_start", "val_auc", "accepted", "trades", "pnl"]].round(3).to_string(index=False))
        m = oos_equity_metrics(wf["oos_trades"], frame, folds.test_start.iloc[0], wf["holdout_start"], args.capital)
        print("Fuera de muestra (walk-forward):")
        print(_fmt_metrics(m))
    print("Hold-out:")
    print(_fmt_metrics(wf["holdout"]["metrics"]))
    return 0


def overlay(args) -> int:
    from .overlay import OverlayParams, daily_bars, overlay_metrics, run_overlay, trend_weights

    bars = ParquetStore(args.root).read(args.asset, "1h")
    if bars.empty:
        raise SystemExit(f"No hay velas de 1h para {args.asset}. Ejecuta backfill.")
    d = daily_bars(bars)
    p = OverlayParams(args.base, args.tactical, args.cost, args.swap)
    start = d.index[min(200, len(d) - 1)]
    rows = {
        "Comprar y mantener": run_overlay(d, pd.Series(1.0, index=d.index), OverlayParams(1, 0, args.cost, args.swap)),
        f"Overlay {p.base:.0%}+{p.tactical:.0%}": run_overlay(d, trend_weights(d, p), p),
    }
    print(f"{args.asset} · timing diario desde {start:%Y-%m-%d} (coste por rotación {args.cost:.2%})")
    for name, res in rows.items():
        r = res.loc[start:].copy()
        r["equity"] = (1 + r["ret"]).cumprod()
        m = overlay_metrics(r)
        print(f"  {name:<20} CAGR {m['cagr']:+.1%} · Sharpe {m['sharpe']:.2f} · DD {m['max_drawdown']:.1%} · "
              f"peso medio {m['avg_weight']:.0%} · cambios/año {m['switches_per_year']:.1f}")
    w = trend_weights(d, p)
    print(f"  Peso objetivo para mañana: {w.iloc[-1]:.0%} (cierre {d.index[-1]:%Y-%m-%d})")
    return 0


def timing_scan(args) -> int:
    """Señal diaria del overlay de timing (NVDA/GOOG en acciones). Avisa solo si cambia el peso."""
    from .overlay import OverlayParams, completed_sessions, daily_bars, format_timing, timing_signal

    names = args.assets or ["NVDA.US", "GOOG.US"]
    store = ParquetStore(args.root)
    notifiers = [ConsoleNotifier()] + ([TelegramNotifier()] if args.telegram else [])
    params = OverlayParams(args.base, args.tactical)
    messages, status = [], 0
    for name in names:
        bars = store.read(name, "1h")
        if bars.empty:
            print(f"{name}: no hay velas de 1h. Ejecuta backfill.", file=sys.stderr)
            status = 1
            continue
        sig = timing_signal(completed_sessions(daily_bars(bars)), name, args.capital / len(names), params)
        if sig.changed or args.always:
            messages.append(format_timing(sig))
        else:
            print(f"{name}: sin cambios ({sig.weight:.0%}, cierre {sig.date:%Y-%m-%d})")
    if messages:
        text = "\n\n".join(messages)
        for n in notifiers:
            n.send(text)
    return status


def scan(args) -> int:
    """Evalúa la última vela cerrada de cada activo y envía las señales nuevas."""
    from .strategy import BaselineParams, baseline_signals, describe_signal

    assets, risk = load_config(args.config)
    store = ParquetStore(args.root)
    state_path = Path(args.state)
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    notifiers = [ConsoleNotifier()] + ([TelegramNotifier()] if args.telegram else [])
    broker = SignalOnlyBroker(notifiers, args.journal)
    xtb_prices = dict(kv.split("=") for kv in (args.xtb_price or []))
    sent = 0
    for name in args.assets or list(assets):
        frame = _load_frame(store, name, args.timeframe)
        sig = baseline_signals(frame, BaselineParams())
        last_ts = frame.index[-1]
        side = int(sig["side"].iloc[-1])
        if side == 0 or state.get(name) == last_ts.isoformat():
            print(f"{name}: sin señal nueva ({last_ts:%Y-%m-%d %H:%M} UTC)")
            continue
        row = frame.iloc[-1]
        signal = Signal(asset=name, side=Side.BUY if side > 0 else Side.SELL, price=float(row.close),
                        atr=float(row.atr14), timeframe=args.timeframe,
                        created_at=datetime.now(timezone.utc),
                        rationale=describe_signal(row, side, sig["setup"].iloc[-1]))
        xp = float(xtb_prices[name]) if name in xtb_prices else None
        try:
            ticket = build_ticket(signal, assets[name], args.capital, risk, xtb_price=xp)
        except RiskRejected as exc:
            print(f"{name}: señal descartada por riesgo: {exc}", file=sys.stderr)
            continue
        broker.submit(ticket)
        state[name] = last_ts.isoformat()
        sent += 1
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="xtb-signals")
    p.add_argument("--config", default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("backfill", help="Descarga histórico de 15m y deriva 1h/4h")
    b.add_argument("--root", default="data", help="Ruta local o s3://bucket/prefijo")
    b.add_argument("--years", type=float, default=5)
    b.add_argument("--assets", nargs="*")
    b.add_argument("--feed", default="sip", choices=["sip", "iex"])
    b.add_argument("--provider", default="alpaca", choices=["alpaca", "yahoo"])
    b.add_argument("--base-tf", default="15m", choices=["15m", "1h"],
                   help="Temporalidad descargada; con Yahoo usar 1h (15m solo cubre 60 días)")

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

    sy = sub.add_parser("synth", help="Genera velas sintéticas (sin ventaja) para probar")
    sy.add_argument("--root", default="data")
    sy.add_argument("--days", type=int, default=1300)
    sy.add_argument("--seed", type=int, default=0)
    sy.add_argument("--assets", nargs="*")

    bt = sub.add_parser("backtest", help="Backtest del baseline con costes de XTB")
    bt.add_argument("--root", default="data")
    bt.add_argument("--asset", required=True)
    bt.add_argument("--timeframe", default="1h", choices=["15m", "1h", "4h"])
    bt.add_argument("--capital", type=float, default=10_000)
    bt.add_argument("--walk-forward", action="store_true")
    bt.add_argument("--train", default="730D")
    bt.add_argument("--test", default="90D")
    bt.add_argument("--holdout", default="365D")
    bt.add_argument("--trades-csv")

    sc = sub.add_parser("scan", help="Busca señales en la última vela cerrada y las envía")
    sc.add_argument("--root", default="data")
    sc.add_argument("--timeframe", default="1h", choices=["15m", "1h", "4h"])
    sc.add_argument("--capital", type=float, required=True)
    sc.add_argument("--assets", nargs="*")
    sc.add_argument("--xtb-price", nargs="*", help="Precios de xStation, p. ej. US100=21000")
    sc.add_argument("--journal", default="journal/signals.jsonl")
    sc.add_argument("--state", default="journal/scan_state.json")
    sc.add_argument("--telegram", action="store_true")

    ml = sub.add_parser("ml-backtest", help="Walk-forward del filtro LightGBM (fase 2)")
    ml.add_argument("--root", default="data")
    ml.add_argument("--asset", required=True)
    ml.add_argument("--timeframe", default="4h", choices=["1h", "4h"])
    ml.add_argument("--capital", type=float, default=10_000)
    ml.add_argument("--train", default="1095D")
    ml.add_argument("--test", default="182D")
    ml.add_argument("--holdout", default="365D")
    ml.add_argument("--horizon", type=int, default=30, help="Velas para resolver la etiqueta")

    ov = sub.add_parser("overlay", help="Timing diario sobre posición base en acciones (fase 2)")
    ov.add_argument("--root", default="data")
    ov.add_argument("--asset", required=True)
    ov.add_argument("--base", type=float, default=0.5)
    ov.add_argument("--tactical", type=float, default=0.5)
    ov.add_argument("--cost", type=float, default=0.0, help="Coste por unidad de rotación, p. ej. 0.005 = conversión de divisa")
    ov.add_argument("--swap", type=float, default=0.0, help="Swap por noche si se usa CFD")

    ts = sub.add_parser("timing-scan", help="Señal diaria de timing para acciones (avisa si cambia el peso)")
    ts.add_argument("--root", default="data")
    ts.add_argument("--capital", type=float, required=True, help="USD asignados al overlay, repartidos a partes iguales")
    ts.add_argument("--assets", nargs="*")
    ts.add_argument("--base", type=float, default=0.5)
    ts.add_argument("--tactical", type=float, default=0.5)
    ts.add_argument("--always", action="store_true", help="Enviar el resumen aunque no haya cambios")
    ts.add_argument("--telegram", action="store_true")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    commands = {"backfill": backfill, "demo-signal": demo_signal, "synth": synth, "backtest": backtest, "scan": scan,
                "ml-backtest": ml_backtest, "overlay": overlay,
                "timing-scan": timing_scan}
    return commands[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
