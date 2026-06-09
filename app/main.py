"""
Corporate RAG — interactive console chat.

Run:
    python3 -m app.main
"""

import logging
import sys

from app.console import ConsoleChatApp


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        stream=sys.stderr,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def main() -> None:
    _configure_logging()
    ConsoleChatApp().run()


if __name__ == "__main__":
    main()
