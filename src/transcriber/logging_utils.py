from __future__ import annotations

import logging


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(f"transcriber.{name}")
    if not logging.getLogger("transcriber").handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
        )
        root = logging.getLogger("transcriber")
        root.addHandler(handler)
        root.setLevel(logging.INFO)
    return logger
