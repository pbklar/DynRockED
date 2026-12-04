"""Tool registry with plug-in discovery.

Built-in tools live in dynrocked.tools.builtin. Third-party packages add tools by declaring an
entry point in their pyproject.toml:

    [project.entry-points."dynrocked.tools"]
    mytool = "mypackage.tools"          # a module whose import registers tools with @tool(...)
    # or "mypackage:register" (callable returning a list of ToolSpec; registered automatically)
"""
from __future__ import annotations

import importlib
import logging
from importlib import metadata
from typing import Dict, Iterable, List

from .spec import ToolSpec

log = logging.getLogger("dynrocked")
ENTRY_POINT_GROUP = "dynrocked.tools"


class Registry:
    def __init__(self):
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.qualname in self._tools:
            raise ValueError(f"tool {spec.qualname!r} is already registered")
        if spec.group is None and spec.name in {s.group for s in self._tools.values() if s.group}:
            raise ValueError(f"tool name {spec.name!r} clashes with a tool group")
        if spec.group and spec.group in {s.name for s in self._tools.values() if s.group is None}:
            raise ValueError(f"group {spec.group!r} clashes with a tool name")
        self._tools[spec.qualname] = spec

    def get(self, qualname: str) -> ToolSpec:
        try:
            return self._tools[qualname]
        except KeyError:
            raise KeyError(f"unknown tool {qualname!r}; known: {sorted(self._tools)}") from None

    def all(self) -> List[ToolSpec]:
        return sorted(self._tools.values(), key=lambda s: (s.group or "", s.category, s.name))

    def by_category(self) -> Dict[str, List[ToolSpec]]:
        out: Dict[str, List[ToolSpec]] = {}
        for spec in self.all():
            out.setdefault(spec.category, []).append(spec)
        return out

    def __contains__(self, qualname: str) -> bool:
        return qualname in self._tools

    def __len__(self) -> int:
        return len(self._tools)


REGISTRY = Registry()


def _entry_points() -> Iterable[metadata.EntryPoint]:
    return metadata.entry_points(group=ENTRY_POINT_GROUP)


def discover(registry: Registry = REGISTRY) -> Registry:
    """Import the built-in tools and every plug-in entry point. Safe to call repeatedly."""
    importlib.import_module("dynrocked.tools.builtin")
    for ep in _entry_points():
        try:
            obj = ep.load()
            if callable(obj) and not isinstance(obj, type(importlib)):
                for spec in obj() or []:
                    if spec.qualname not in registry:
                        registry.register(spec)
        except Exception:                                # a broken plug-in must not break dynrocked
            log.exception("could not load tool plug-in %s", ep.name)
    return registry
