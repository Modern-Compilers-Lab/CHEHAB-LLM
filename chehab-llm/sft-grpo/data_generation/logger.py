import logging
import sys
import json
from datetime import datetime
from typing import Any

class JsonFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    def format(self, record: logging.LogRecord) -> str:
        log_record = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "module": record.module,
            "message": record.getMessage(),
        }
        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_record)

def setup_logger(name: str = "dataset_builder", level: int = logging.INFO):
    """Configure a production-grade logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Avoid duplicate handlers
    if not logger.handlers:
        # Standard Out Handler
        stdout_handler = logging.StreamHandler(sys.stdout)
        stdout_handler.setFormatter(JsonFormatter())
        logger.addHandler(stdout_handler)
        
        # Also log to a file for persistence
        file_handler = logging.FileHandler("dataset_builder.log")
        file_handler.setFormatter(JsonFormatter())
        logger.addHandler(file_handler)
        
    return logger

# Global logger instance
logger = setup_logger()
