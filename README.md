# xtb-signals

Motor de señales para operar **a mano** en XTB (xStation 5). XTB cerró su xAPI el
14-03-2025, así que el bot no ejecuta órdenes: calcula la operación completa y te la
envía para que la ejecutes tú. Plan completo: *Plan: Bot de IA para invertir con XTB*.

## Fase 0: base

| Pieza | Dónde | Qué hace |
| --- | --- | --- |
| `BrokerAdapter` | `src/xtb_signals/brokers/base.py` | Interfaz de salida de órdenes que sustituye al cliente xAPI |
| `SignalOnlyBroker` | `brokers/signal_only.py` | Envía la señal por consola/Telegram y la registra en un diario JSONL; `mark_taken` y `mark_closed` registran lo que ejecutaste |
| Risk sizing | `risk/sizing.py` | SL = 2×ATR, TP 1:2, trailing a 1:1, 1 % de riesgo (máx. 2 %), volumen redondeado hacia abajo; rechaza la señal si el lote mínimo supera el riesgo |
| Proveedor Alpaca | `data/providers/alpaca.py` | Velas 15m ajustadas por splits, con paginación y reintentos |
| Almacén Parquet | `data/store.py` | `asset=/timeframe=/year=.parquet`, local o `s3://`; escrituras idempotentes |
| Agregación | `data/resample.py` | 15m → 1h y 4h alineadas a las 09:30 ET (sesión NASDAQ) |
| Calidad | `data/quality.py` | Duplicados, OHLC incoherente, huecos de sesión, saltos de precio (splits sin ajustar) |
| CLI | `cli.py` | `backfill` y `demo-signal` |

## Fase 1: baseline y backtesting

| Pieza | Dónde | Qué hace |
| --- | --- | --- |
| Indicadores | `features/indicators.py` | EMA 20/50/200 y alineación, RSI 14, MACD 12/26/9, Bollinger 20/2 (%B, ancho), ATR 14 (y z-score), volumen relativo; unión 4h por hora de cierre, sin look-ahead |
| Estrategia baseline | `strategy/baseline.py` | Continuación de tendencia (retroceso a EMA20) y reversión a la media (vuelta dentro de Bollinger), filtradas por tendencia de 4h y volatilidad |
| Motor de backtest | `backtest/engine.py` | Entrada en la apertura siguiente, SL 2×ATR, TP 1:2, trailing desde 1:1, gaps, spread, deslizamiento, swap nocturno, circuit breaker tras 3 pérdidas |
| Métricas y criterios | `backtest/metrics.py` | PF, Sharpe, drawdown, acierto, esperanza en R, comparación con comprar y mantener; criterios del plan para pasar a paper |
| Walk-forward | `backtest/walkforward.py` | Rejilla de parámetros en 2 años, prueba en 3 meses, avanza; reserva 12 meses de hold-out |
| Escaneo | `cli.py scan` | Evalúa la última vela cerrada y envía la señal una sola vez por vela |

Los costes de `config/assets.yaml` (sección `costs`) son estimaciones conservadoras: hay que
contrastarlos con las condiciones de XTB.

US100 se calcula sobre **QQQ** como proxy. Los niveles se trasladan en porcentaje al
precio de US100 en xStation, que hay que indicar con `--xtb-price`.

## Fase 2: filtro LightGBM y timing sobre posición base

| Pieza | Dónde | Qué hace |
| --- | --- | --- |
| Etiquetas | `ml/labels.py` | Triple barrera con las reglas del motor (SL 2×ATR, TP 1:2, horizonte en velas; si una vela toca ambos, cuenta el SL) |
| Candidatos y features | `ml/dataset.py` | Candidato en cada vela con tendencia EMA50/200 confirmada en 4h; 26 features adimensionales orientadas al lado |
| Filtro LightGBM | `ml/filter.py` | Walk-forward (3 años / 6 meses / hold-out 1 año) con purga de etiquetas; umbral elegido en validación interna por esperanza en R; no opera el bloque si el AUC de validación < 0,52 |
| Timing sobre posición base | `overlay/timing.py` | Acciones al contado: 50 % fijo + 50 % táctico cuando cierre > EMA200 y EMA50 > EMA200 (diario), ejecución en la apertura siguiente |

```bash
pip install -e ".[dev,ml]"
xtb-signals ml-backtest --root data --asset US100 --timeframe 4h
xtb-signals overlay --root data --asset NVDA.US --cost 0.005   # 0,5 % de conversión de divisa
xtb-signals timing-scan --root data --capital 10000 --telegram  # señal diaria; avisa solo si cambia
```

La señal diaria corre sola con `.github/workflows/timing-signals.yml` (lunes a viernes, 21:45 UTC).
Necesita los secretos `ALPACA_API_KEY_ID`, `ALPACA_API_SECRET_KEY`, `TELEGRAM_BOT_TOKEN` y
`TELEGRAM_CHAT_ID`, y opcionalmente la variable `TIMING_CAPITAL` (USD del overlay, 10000 por defecto).

Resultado con datos de Alpaca 2016-2026: el filtro LightGBM **no** supera al baseline
(PF fuera de muestra 0,64-1,09 en las 4 variantes probadas). El overlay de timing mejora
el Sharpe y el drawdown frente a comprar y mantener en NVDA, GOOG y QQQ con acciones al
contado, pero no con CFD (el swap diario se come la ventaja).

## Uso

```bash
pip install -e ".[dev]"          # añade ,s3 para escribir en S3
cp .env.example .env              # rellena las claves y exporta las variables
pytest                            # 44 tests

# Sin claves: ~2 años de 1h desde Yahoo Finance (pip install -e ".[yahoo]")
xtb-signals -v backfill --root data --provider yahoo --base-tf 1h

# Descarga 5 años de 15m de Alpaca y deriva 1h/4h (local o s3://bucket/xtb)
xtb-signals -v backfill --root data --years 5

# Sin claves todavía: datos sintéticos para probar el circuito (no validan nada)
xtb-signals synth --root data

# Backtest del baseline y walk-forward
xtb-signals backtest --root data --asset NVDA.US
xtb-signals backtest --root data --asset NVDA.US --walk-forward

# Buscar señales en la última vela y enviarlas (p. ej. cada hora con cron o EventBridge)
xtb-signals scan --root data --capital 10000 --xtb-price US100=21000 --telegram

# Señal de prueba con tu capital
xtb-signals demo-signal --asset NVDA.US --side BUY --price 180 --atr 2.5 --capital 10000
xtb-signals demo-signal --asset US100 --side SELL --price 520 --atr 3 --capital 50000 --xtb-price 21000 --telegram
```

## Antes de operar con esto

- Verifica en xStation (Especificación del instrumento) el valor por punto y el lote
  mínimo de US100, NVDA.US y GOOG.US y ajústalos en `config/assets.yaml`.
- El baseline solo pasa a paper si cumple los criterios del plan con datos reales y fuera
  de muestra. Los resultados con datos sintéticos no significan nada.
- El código anterior basado en xAPI está en `legacy/` (ver `legacy/NOTA.md`).
