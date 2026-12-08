"""Adaptador de solo señales: avisa al usuario y registra cada ticket.

No ejecuta nada. El usuario opera a mano en xStation 5 y luego marca si tomó
la señal (``mark_taken``), lo que permite comparar la estrategia teórica con
la ejecución real.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ..models import OrderTicket
from ..notify.base import Notifier
from ..notify.format import format_ticket
from .base import BrokerAdapter, Submission


class SignalOnlyBroker(BrokerAdapter):
    name = "signal_only"

    def __init__(self, notifiers: list[Notifier], journal_path: str | Path):
        if not notifiers:
            raise ValueError("Hace falta al menos un canal de aviso")
        self.notifiers = notifiers
        self.journal_path = Path(journal_path)
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, record: dict) -> None:
        with self.journal_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _records(self) -> list[dict]:
        if not self.journal_path.exists():
            return []
        return [json.loads(line) for line in self.journal_path.read_text(encoding="utf-8").splitlines() if line]

    def submit(self, ticket: OrderTicket) -> Submission:
        ticket_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc)
        text = format_ticket(ticket) + f"\nID: {ticket_id}"
        errors = []
        for n in self.notifiers:
            try:
                n.send(text)
            except Exception as exc:  # un canal caído no debe bloquear a los demás
                errors.append(f"{type(n).__name__}: {exc}")
        status = "rejected" if len(errors) == len(self.notifiers) else "sent"
        self._append({"type": "ticket", "id": ticket_id, "at": now.isoformat(), "status": status,
                      "errors": errors, "ticket": ticket.to_dict()})
        return Submission(ticket_id, status, self.name, now, "; ".join(errors))

    def mark_taken(self, ticket_id: str, fill_price: float, volume: float | None = None) -> None:
        if not any(r.get("id") == ticket_id and r["type"] == "ticket" for r in self._records()):
            raise KeyError(f"Ticket {ticket_id} no encontrado")
        self._append({"type": "taken", "id": ticket_id, "at": datetime.now(timezone.utc).isoformat(),
                      "fill_price": fill_price, "volume": volume})

    def mark_closed(self, ticket_id: str, exit_price: float, reason: str = "") -> None:
        self._append({"type": "closed", "id": ticket_id, "at": datetime.now(timezone.utc).isoformat(),
                      "exit_price": exit_price, "reason": reason})

    def open_tickets(self) -> list[dict]:
        recs = self._records()
        taken = {r["id"] for r in recs if r["type"] == "taken"}
        closed = {r["id"] for r in recs if r["type"] == "closed"}
        return [r for r in recs if r["type"] == "ticket" and r["id"] in taken - closed]
