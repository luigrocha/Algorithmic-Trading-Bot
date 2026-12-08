"""Envío de mensajes por la Bot API de Telegram."""
from __future__ import annotations

import os

import requests


class TelegramNotifier:
    API = "https://api.telegram.org/bot{token}/sendMessage"

    def __init__(self, token: str | None = None, chat_id: str | None = None, session=None, timeout: float = 10):
        self.token = token or os.environ.get("TELEGRAM_BOT_TOKEN")
        self.chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID")
        if not self.token or not self.chat_id:
            raise ValueError("Faltan TELEGRAM_BOT_TOKEN o TELEGRAM_CHAT_ID")
        self.session = session or requests.Session()
        self.timeout = timeout

    def send(self, text: str) -> None:
        resp = self.session.post(
            self.API.format(token=self.token),
            json={"chat_id": self.chat_id, "text": text, "disable_web_page_preview": True},
            timeout=self.timeout,
        )
        resp.raise_for_status()
