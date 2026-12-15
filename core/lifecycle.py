"""Small lifecycle primitives for cancellable background capabilities."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event, Lock, Thread
from typing import Callable, Optional


@dataclass(frozen=True)
class ServiceStatus:
    name: str
    running: bool
    error: str = ""


class ManagedService:
    def __init__(self, name: str, target: Callable[[Event], None]):
        self.name = name
        self._target = target
        self._stop = Event()
        self._lock = Lock()
        self._thread: Optional[Thread] = None
        self._error = ""

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self._error = ""
            self._thread = Thread(target=self._run, name=f"nova-{self.name}", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        try:
            self._target(self._stop)
        except Exception as exc:
            with self._lock:
                self._error = f"{type(exc).__name__}: {exc}"

    def stop(self, timeout: float = 5.0) -> bool:
        self._stop.set()
        thread = self._thread
        if thread:
            thread.join(timeout=max(0.0, timeout))
            return not thread.is_alive()
        return True

    def status(self) -> ServiceStatus:
        thread = self._thread
        return ServiceStatus(self.name, bool(thread and thread.is_alive()), self._error)

    @property
    def stop_event(self) -> Event:
        return self._stop
