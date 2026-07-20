import logging, sys
from pathlib import Path


def setup_logger(name="PhysCity", output_dir=None, rank=0):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO if rank == 0 else logging.WARNING)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s][%(levelname)s][rank=%(rank)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    class RankFilter(logging.Filter):
        def filter(self, record):
            record.rank = rank
            return True

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    sh.addFilter(RankFilter())
    logger.addHandler(sh)

    if output_dir and rank == 0:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(output_dir) / "train.log")
        fh.setFormatter(fmt)
        fh.addFilter(RankFilter())
        logger.addHandler(fh)
    return logger


def mark_log_good(logger, output_dir, log_name="train.log"):
    if output_dir is None:
        return None

    output_path = Path(output_dir)
    src = output_path / log_name
    dst = output_path / f"good_{log_name}"

    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            handler.flush()
            handler.close()
            logger.removeHandler(handler)

    if not src.exists():
        return None
    src.replace(dst)
    return dst
