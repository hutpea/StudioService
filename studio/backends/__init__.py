"""Backends the gateway loads and calls: the interface (base.Backend) and the child-process kind (process.py)."""
from .base import Backend, BackendError
from .process import ProcessBackend

__all__ = ["Backend", "BackendError", "ProcessBackend"]
