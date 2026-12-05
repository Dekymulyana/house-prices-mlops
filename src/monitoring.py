"""
Modul monitoring: tracking performa sistem dan model health.
"""
import time
import psutil
from functools import wraps
from src.logger import monitoring_logger as logger


def get_system_metrics() -> dict:
    """Ambil metrik sistem saat ini."""
    metrics = {
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "memory_percent": psutil.virtual_memory().percent,
        "memory_used_mb": round(psutil.virtual_memory().used / (1024 * 1024), 2),
        "disk_percent": psutil.disk_usage("/").percent,
    }
    return metrics


def log_system_metrics():
    """Log metrik sistem ke logger."""
    metrics = get_system_metrics()
    logger.info("System metrics", extra=metrics)
    return metrics


def track_prediction_time(func):
    """Decorator untuk tracking waktu prediksi."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        duration = time.time() - start

        logger.info(
            "Prediction latency",
            extra={
                "duration_seconds": round(duration, 4),
                "function": func.__name__,
            },
        )
        return result
    return wrapper


class RequestTracker:
    """Track jumlah dan status request API."""

    def __init__(self):
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0

    def record_success(self):
        self.total_requests += 1
        self.successful_requests += 1
        logger.info(
            "Request berhasil",
            extra={
                "total": self.total_requests,
                "success": self.successful_requests,
                "failed": self.failed_requests,
            },
        )

    def record_failure(self, error: str):
        self.total_requests += 1
        self.failed_requests += 1
        logger.error(
            "Request gagal",
            extra={
                "error": error,
                "total": self.total_requests,
                "failed": self.failed_requests,
            },
        )

    def get_stats(self) -> dict:
        return {
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "success_rate": (
                round(self.successful_requests / self.total_requests * 100, 2)
                if self.total_requests > 0
                else 0
            ),
        }


# Singleton tracker
request_tracker = RequestTracker()
