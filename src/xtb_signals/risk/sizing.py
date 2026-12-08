"""Convierte una señal en una orden dimensionada según el protocolo de riesgo.

SL = sl_atr_mult x ATR; TP = SL x min_reward_risk; riesgo = capital x risk_pct.
El volumen se redondea HACIA ABAJO al paso de lote: nunca se arriesga más de lo
permitido. Si el lote mínimo ya excede el riesgo, la señal se rechaza.
"""
from __future__ import annotations

import math
from datetime import timedelta

from ..models import AssetSpec, OrderTicket, RiskConfig, Side, Signal


class RiskRejected(Exception):
    """La señal no cumple el protocolo de riesgo y no debe enviarse."""


def _floor_to_step(value: float, step: float) -> float:
    steps = math.floor(value / step + 1e-9)
    decimals = max(0, -int(math.floor(math.log10(step)))) if step < 1 else 0
    return round(steps * step, decimals)


def build_ticket(
    signal: Signal,
    spec: AssetSpec,
    capital: float,
    risk: RiskConfig,
    risk_pct: float | None = None,
    xtb_price: float | None = None,
) -> OrderTicket:
    """Dimensiona la señal.

    Para activos proxy (US100 calculado sobre QQQ) las distancias se calculan en %
    y se trasladan al precio de xStation, que hay que pasar en ``xtb_price``.
    """
    risk_pct = risk.risk_pct if risk_pct is None else risk_pct
    if not 0 < risk_pct <= risk.max_risk_pct:
        raise RiskRejected(f"Riesgo {risk_pct:.2%} fuera del rango permitido (máx. {risk.max_risk_pct:.0%})")
    if capital <= 0:
        raise RiskRejected("Capital no válido")
    if signal.atr <= 0 or signal.price <= 0:
        raise RiskRejected("Precio o ATR no válidos")

    sl_pct = risk.sl_atr_mult * signal.atr / signal.price
    notes: list[str] = []
    if spec.proxy:
        if xtb_price is None:
            raise RiskRejected(
                f"{spec.name} se calcula sobre {spec.data_symbol}: hace falta el precio actual de xStation (xtb_price)"
            )
        entry = xtb_price
        notes.append(f"Calculado sobre {spec.data_symbol}; niveles trasladados en % al precio de {spec.xtb_symbol}.")
    else:
        entry = xtb_price if xtb_price is not None else signal.price

    sl_dist = entry * sl_pct
    tp_dist = sl_dist * risk.min_reward_risk
    sign = 1 if signal.side is Side.BUY else -1
    stop_loss = entry - sign * sl_dist
    take_profit = entry + sign * tp_dist
    trailing_trigger = entry + sign * sl_dist

    budget = capital * risk_pct
    loss_per_lot = sl_dist * spec.value_per_point_per_lot
    volume = _floor_to_step(budget / loss_per_lot, spec.lot_step)
    if volume < spec.min_lot:
        min_risk = spec.min_lot * loss_per_lot
        raise RiskRejected(
            f"El lote mínimo ({spec.min_lot}) arriesgaría {min_risk:.2f} USD "
            f"({min_risk / capital:.2%}), por encima del {risk_pct:.2%} permitido"
        )
    risk_amount = volume * loss_per_lot

    decimals = 2
    return OrderTicket(
        asset=spec.name,
        xtb_symbol=spec.xtb_symbol,
        side=signal.side,
        entry=round(entry, decimals),
        stop_loss=round(stop_loss, decimals),
        take_profit=round(take_profit, decimals),
        volume=volume,
        risk_amount=round(risk_amount, 2),
        risk_pct=round(risk_amount / capital, 5),
        reward_risk=risk.min_reward_risk,
        sl_pct=round(sl_pct, 5),
        trailing_trigger=round(trailing_trigger, decimals),
        valid_until=signal.created_at + timedelta(minutes=risk.signal_valid_minutes),
        timeframe=signal.timeframe,
        probability=signal.probability,
        rationale=signal.rationale,
        notes=notes,
    )
