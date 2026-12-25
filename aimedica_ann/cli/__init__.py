"""Командная строка."""

__all__ = ["main", "build_parser"]


def __getattr__(name):
    if name in ("main", "build_parser"):
        from . import main as _m
        return getattr(_m, name)
    raise AttributeError(name)
