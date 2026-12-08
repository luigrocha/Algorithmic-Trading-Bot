"""Interfaz común de salida de órdenes.

Sustituye al antiguo cliente xAPI (cerrado por XTB el 14-03-2025). Hoy solo existe
``SignalOnlyBroker``; un adaptador de ejecución (IBKR, Alpaca) implementaría la
misma interfaz sin tocar el motor de señales.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

from ..models import OrderTicket


@dataclass(frozen=True)
class Submission:
    ticket_id: str
    status: str          # "sent" | "filled" | "rejected"
    broker: str
    at: datetime
    detail: str = ""


class BrokerAdapter(ABC):
    name: str = "base"

    @abstractmethod
    def submit(self, ticket: OrderTicket) -> Submission:
        """Entrega la orden: la envía al usuario o al bróker."""

    @abstractmethod
    def open_tickets(self) -> list[dict]:
        """Órdenes abiertas según la fuente de verdad del adaptador."""
