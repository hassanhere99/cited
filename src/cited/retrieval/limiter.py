import threading
from collections.abc import Iterator
from contextlib import contextmanager


class BusyError(Exception):
    """No capacity became available within the queue timeout."""


class ConcurrencyLimiter:
    def __init__(self, max_concurrent: int, queue_timeout_s: float) -> None:
        self._semaphore = threading.BoundedSemaphore(max_concurrent)
        self._timeout = queue_timeout_s

    @contextmanager
    def slot(self) -> Iterator[None]:
        if not self._semaphore.acquire(timeout=self._timeout):
            raise BusyError
        try:
            yield
        finally:
            self._semaphore.release()
