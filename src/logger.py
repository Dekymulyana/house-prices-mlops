import logging
import os
import sys
from datetime import datetime
from pythonjsonlogger import jsonlogger
from src.config import LOG_DIR


def setup_logger(name, log_file=None):
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    json_format = "%(asctime)s %(name)s %(levelname)s %(message)s"
    formatter = jsonlogger.JsonFormatter(json_format)

    # console
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # file
    if log_file is None:
        log_file = os.path.join(LOG_DIR, f"{name}_{datetime.now():%Y%m%d}.log")
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


preprocessing_logger = setup_logger("preprocessing")
training_logger = setup_logger("training")
api_logger = setup_logger("api")
monitoring_logger = setup_logger("monitoring")
