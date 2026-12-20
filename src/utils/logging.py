"""!
@file src/utils/logging.py
@brief Consistent logging setup for pipeline scripts and the web application.

@author nitya
"""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from typing import Iterator

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """!
    @brief Return a named logger, configuring the root logger on first use.

    If the root logger has no handlers yet, a stdout handler with the shared `_FORMAT`
    (time as `HH:MM:SS`) is attached and the root level is set to `INFO`. Existing
    handlers are left untouched.
    @param name Logger name, usually `__name__`.
    @return The logger for `name`.
    @throws None.
    """
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt="%H:%M:%S"))
        root.addHandler(handler)
        root.setLevel(logging.INFO)
    return logging.getLogger(name)


@contextmanager
def log_duration(logger: logging.Logger, label: str) -> Iterator[None]:
    """!
    @brief Context manager that logs the start of a step and its wall-clock duration.

    Logs `"{label} ..."` on entry and `"{label} done in {seconds}s"` on normal exit. If the
    body raises, the exception propagates and no completion line is logged.
    @param logger Logger to write to.
    @param label Step name used in both messages.
    @return Generator yielding `None` once (the `with` body runs at the yield).
    @throws None. Exceptions raised inside the `with` body propagate unchanged.
    """
    start = time.perf_counter()
    logger.info("%s ...", label)
    yield
    logger.info("%s done in %.1fs", label, time.perf_counter() - start)
