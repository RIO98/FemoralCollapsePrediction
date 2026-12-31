import logging
import os
from typing import Optional, Set, Tuple

logs: Set[Tuple[str, int]] = set()


def init_log(name: str, level: int = logging.INFO) -> Optional[logging.Logger]:
    if (name, level) in logs:
        return logging.getLogger(name)  # Return existing logger if already initialized

    logs.add((name, level))
    logger: logging.Logger = logging.getLogger(name)
    logger.setLevel(level)

    ch: logging.StreamHandler = logging.StreamHandler()
    ch.setLevel(level)

    if "SLURM_PROCID" in os.environ:
        rank: int = int(os.environ["SLURM_PROCID"])
        logger.addFilter(lambda record: rank == 0)
    else:
        rank: int = 0

    format_str: str = "[%(asctime)s][%(levelname)8s] %(message)s"
    formatter: logging.Formatter = logging.Formatter(format_str)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


logger: Optional[logging.Logger] = init_log('global', logging.INFO)

if logger:  # Ensure logger is not None before setting propagate
    logger.propagate = False
