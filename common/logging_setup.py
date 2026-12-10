import contextvars, logging, sys
from pythonjsonlogger import jsonlogger

request_id_var = contextvars.ContextVar("request_id", default="-")

class ContextFilter(logging.Filter):
    def __init__(self, service):
        super().__init__()
        self.service = service
    def filter(self, record):
        record.service = self.service
        if not hasattr(record, "request_id"):
            record.request_id = request_id_var.get()
        return True

def get_logger(service: str) -> logging.Logger:
    logger = logging.getLogger(service)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(jsonlogger.JsonFormatter(
            "%(asctime)s %(levelname)s %(service)s %(request_id)s %(message)s",
            rename_fields={"asctime": "timestamp", "levelname": "level"}))
        handler.addFilter(ContextFilter(service))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger