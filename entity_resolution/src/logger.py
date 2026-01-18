"""
A module that gets the default logger of the application.
"""

import logging
from functools import lru_cache
from logging import getLogger

from uvicorn.logging import DefaultFormatter



@lru_cache
def get_logger(name: str = "bn-active-learning") -> logging.Logger:
    """gets the default logger of the application"""
    logger = getLogger(name)
    logger.setLevel(logging.INFO)
    parent = getattr(logger, "parent", None)
    parent_handlers = getattr(parent, "handlers", None) or []
    handlers = [handler.__class__ for handler in parent_handlers]
    if logging.StreamHandler not in handlers:
        logger.addHandler(logging.StreamHandler())
        logger.handlers[0].setFormatter(
            DefaultFormatter(fmt="%(levelprefix)s %(message)s")
        )
    return logger
