"""Retry Chroma's completed SQLite transactions only for native SQLITE_BUSY."""
import time


def is_chroma_busy(error: BaseException) -> bool:
    return (type(error).__module__.startswith("chromadb.")
            and "(code: 5) database is locked" in str(error))


def retry_chroma_busy(operation):
    # Match the engine SQLite connector's existing 6000ms contention window.
    # Rust Chroma does not expose its pooled connections' busy_timeout here.
    deadline = time.monotonic() + 6.0
    while True:
        try:
            return operation()
        except Exception as error:
            remaining = deadline - time.monotonic()
            if not is_chroma_busy(error) or remaining <= 0:
                raise
            time.sleep(min(0.05, remaining))
