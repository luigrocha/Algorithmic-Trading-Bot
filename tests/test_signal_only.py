import json
from datetime import datetime, timezone

from xtb_signals.brokers import SignalOnlyBroker
from xtb_signals.config import load_config
from xtb_signals.models import Side, Signal
from xtb_signals.notify import TelegramNotifier
from xtb_signals.risk import build_ticket

ASSETS, RISK = load_config()


class Collect:
    def __init__(self):
        self.msgs = []

    def send(self, text):
        self.msgs.append(text)


class Broken:
    def send(self, text):
        raise ConnectionError("sin red")


def ticket():
    s = Signal("NVDA.US", Side.BUY, 180.0, 2.5, "1h", datetime(2026, 12, 8, tzinfo=timezone.utc),
               probability=0.64, rationale="Ruptura con volumen 1,8x")
    return build_ticket(s, ASSETS["NVDA.US"], 10_000, RISK)


def test_submit_sends_spanish_message_and_journals(tmp_path):
    c = Collect()
    b = SignalOnlyBroker([c], tmp_path / "j.jsonl")
    sub = b.submit(ticket())
    assert sub.status == "sent"
    msg = c.msgs[0]
    assert "COMPRA NVDA.US" in msg and "Stop loss: 175,00" in msg and "Volumen: 20 lotes" in msg
    assert sub.ticket_id in msg
    rec = json.loads((tmp_path / "j.jsonl").read_text().splitlines()[0])
    assert rec["ticket"]["side"] == "BUY"


def test_one_broken_channel_does_not_block_others(tmp_path):
    c = Collect()
    sub = SignalOnlyBroker([Broken(), c], tmp_path / "j.jsonl").submit(ticket())
    assert sub.status == "sent" and c.msgs and "sin red" in sub.detail


def test_all_channels_broken_is_rejected(tmp_path):
    sub = SignalOnlyBroker([Broken()], tmp_path / "j.jsonl").submit(ticket())
    assert sub.status == "rejected"


def test_taken_and_closed_lifecycle(tmp_path):
    b = SignalOnlyBroker([Collect()], tmp_path / "j.jsonl")
    sub = b.submit(ticket())
    assert b.open_tickets() == []
    b.mark_taken(sub.ticket_id, fill_price=180.3)
    assert [r["id"] for r in b.open_tickets()] == [sub.ticket_id]
    b.mark_closed(sub.ticket_id, exit_price=190.0, reason="TP")
    assert b.open_tickets() == []


def test_telegram_posts_to_bot_api():
    calls = []

    class Resp:
        def raise_for_status(self):
            pass

    class Sess:
        def post(self, url, json, timeout):
            calls.append((url, json))
            return Resp()

    TelegramNotifier("TOKEN", "42", session=Sess()).send("hola")
    assert calls == [("https://api.telegram.org/botTOKEN/sendMessage",
                      {"chat_id": "42", "text": "hola", "disable_web_page_preview": True})]
