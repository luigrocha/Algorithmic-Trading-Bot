# xtb-signals · Fase 0

Motor de señales para operar **a mano** en XTB (xStation 5). XTB cerró su xAPI el
14-03-2025, así que el bot no ejecuta órdenes: calcula la operación completa y te la
envía para que la ejecutes tú. Plan completo: *Plan: Bot de IA para invertir con XTB*.

## Qué incluye la fase 0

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

US100 se calcula sobre **QQQ** como proxy. Los niveles se trasladan en porcentaje al
precio de US100 en xStation, que hay que indicar con `--xtb-price`.

## Uso

```bash
pip install -e ".[dev]"          # añade ,s3 para escribir en S3
cp .env.example .env              # rellena las claves y exporta las variables
pytest                            # 24 tests

# Descarga 5 años de 15m y deriva 1h/4h (local o s3://bucket/xtb)
xtb-signals -v backfill --root data --years 5

# Señal de prueba con tu capital
xtb-signals demo-signal --asset NVDA.US --side BUY --price 180 --atr 2.5 --capital 10000
xtb-signals demo-signal --asset US100 --side SELL --price 520 --atr 3 --capital 50000 --xtb-price 21000 --telegram
```

## Antes de operar con esto

- Verifica en xStation (Especificación del instrumento) el valor por punto y el lote
  mínimo de US100, NVDA.US y GOOG.US y ajústalos en `config/assets.yaml`.
- Las señales de `demo-signal` son manuales: el modelo llega en las fases 1 y 2.
- El código anterior basado en xAPI está en `legacy/` (ver `legacy/NOTA.md`).
