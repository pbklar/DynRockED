"""User settings (recent files, theme, window size) in a small JSON file."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

MAX_RECENT = 10


def default_path() -> Path:
    base = os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "dynrocked" / "settings.json"


@dataclass
class Settings:
    recent: list = field(default_factory=list)
    theme: str = "light"                      # 'light' | 'dark'
    geometry: str = ""                        # e.g. '1200x760+80+60'
    auto_plots: bool = True                   # open a frame and a reflection plot when a JANA job is loaded
    path: Path = field(default_factory=default_path, repr=False)

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        default = path is None
        path = Path(path) if path else default_path()
        s = cls(path=path)
        source = path
        if default and not path.exists() and (path.parent.parent / "edkit" / path.name).exists():
            source = path.parent.parent / "edkit" / path.name      # settings of the former name 'edkit'
        try:
            raw = json.loads(source.read_text(encoding="utf-8"))
            for f in fields(cls):
                if f.name != "path" and f.name in raw and isinstance(raw[f.name], type(getattr(s, f.name))):
                    setattr(s, f.name, raw[f.name])
        except (OSError, ValueError):
            pass                                # missing or corrupt file: start with defaults
        return s

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = {k: v for k, v in asdict(self).items() if k != "path"}
            self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError:
            pass                                # settings are a convenience, never fatal

    def add_recent(self, p) -> None:
        p = str(p)
        self.recent = [p] + [r for r in self.recent if r != p][:MAX_RECENT - 1]
