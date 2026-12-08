from __future__ import annotations

import sys


class ConsoleNotifier:
    def __init__(self, stream=None):
        self.stream = stream or sys.stdout

    def send(self, text: str) -> None:
        print(text, file=self.stream)
