"""Mensaje de señal en español, pensado para leerlo en el móvil y ejecutar en xStation."""
from __future__ import annotations

from ..models import OrderTicket, Side


def _fmt(x: float) -> str:
    return f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def format_ticket(t: OrderTicket) -> str:
    action = "COMPRA" if t.side is Side.BUY else "VENTA"
    lines = [
        f"{action} {t.xtb_symbol} ({t.timeframe})",
        f"Entrada: {_fmt(t.entry)}",
        f"Stop loss: {_fmt(t.stop_loss)} ({t.sl_pct:.2%})",
        f"Take profit: {_fmt(t.take_profit)} (R:B 1:{t.reward_risk:g})",
        f"Volumen: {t.volume:g} lotes",
        f"Riesgo: {_fmt(t.risk_amount)} USD ({t.risk_pct:.2%} del capital)",
        f"Trailing: al llegar a {_fmt(t.trailing_trigger)} (1:1) mueve el SL a break-even",
        f"Válida hasta: {t.valid_until:%Y-%m-%d %H:%M} UTC",
    ]
    if t.probability is not None:
        lines.append(f"Probabilidad del modelo: {t.probability:.0%}")
    if t.rationale:
        lines.append(f"Motivo: {t.rationale}")
    lines.extend(t.notes)
    lines.append("Señal informativa, no es asesoramiento financiero.")
    return "\n".join(lines)
