"""Minimal dataclass config builder extracted from SpireNet `spire.train` (MIT, YuuLuo).

Keeping this tiny helper inside the vendored pure-Python `spire` runtime removes the need to
pull in SpireNet's 45 training-only modules when running local mod inference.
"""
from __future__ import annotations

import dataclasses
import types
import typing
from collections.abc import Mapping
from typing import Any


def build(cls: Any, data: Any) -> Any:
    """Recursively build dataclass ``cls`` from plain data (TOML / JSON); unknown keys raise."""
    if data is None:
        return None
    if isinstance(cls, type) and dataclasses.is_dataclass(cls):
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(f"{cls.__name__}: expected a table, got {data!r}")
        hints = typing.get_type_hints(cls)
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - names
        if unknown:
            raise ValueError(f"{cls.__name__}: unknown keys {sorted(unknown)}")
        return cls(**{k: build(hints[k], v) for k, v in data.items()})
    origin = typing.get_origin(cls)
    args = typing.get_args(cls)
    if origin in (typing.Union, types.UnionType):
        inner = [a for a in args if a is not type(None)]
        return build(inner[0], data) if len(inner) == 1 else data
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(build(args[0], x) for x in data)
        return tuple(build(a, x) for a, x in zip(args, data))
    if cls is float and isinstance(data, int):
        return float(data)
    return data
