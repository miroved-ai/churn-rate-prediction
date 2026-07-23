import logging


def get_root_logger():

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler()) if not logger.hasHandlers() else None
    return logger
