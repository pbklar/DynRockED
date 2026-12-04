"""Tree of the datasets in the session, grouped by kind (JANA jobs, PETS2 jobs, ...): blocks with their frames,
reflections and statistics."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable, Optional

from ..core.datasets import KINDS, Dataset
from ..core.session import Session
from . import theme


def _node_texts(ds: Dataset) -> list[tuple[str, str]]:
    """[(key, text)] child rows of a block."""
    rows = []
    m = ds.meta
    if m.source_format == "pets2":
        files = m.info.get("files", {})
        rows.append(("frames", f"{len(ds.frames)} images"))
        found = [f"{len(files.get(k, []))} {k}" for k in ("cif_pets", "rprofall", "rprofstr") if files.get(k)]
        rows.append(("files", "  ·  ".join(found) if found else "no cif_pets / rprof files yet"))
        if m.cell:
            sym = "  ".join(x for x in (m.info.get("centering"), m.info.get("laue")) if x)
            rows.append(("cell", "cell " + " ".join(f"{v:.3f}" for v in m.cell[:3]) + " "
                         + " ".join(f"{v:.1f}" for v in m.cell[3:6]) + (f"   {sym}" if sym else "")))
    elif ds.frames is not None:
        rows.append(("frames", f"{len(ds.frames)} frames"))
    if ds.reflections is not None:
        s = m.stats
        nobs = f"{s['Nobs']}/" if "Nobs" in s else ""
        rows.append(("reflections", f"{nobs}{len(ds.reflections)} reflections"))
        if m.source_format == "rprof":
            rows.append(("profiles", f"{m.info.get('profiles', '?')} profiles"))
        if all(k in s and s[k] == s[k] for k in ("Robs", "Rall")):
            rows.append(("r", f"Robs {100 * s['Robs']:.2f} %   Rall {100 * s['Rall']:.2f} %"))
    geometry = m.info.get("geometry", m.geometry) if m.source_format == "pets2" else m.geometry
    info = [x for x in (geometry, None if m.wavelength is None else f"λ {m.wavelength:g} Å") if x]
    if info:
        rows.append(("info", "  ·  ".join(info)))
    return rows


class SessionTree(ttk.Frame):
    def __init__(self, parent, session: Session, on_select: Callable[[Optional[int]], None],
                 context_menu: Callable[[tk.Menu, int], None] | None = None):
        super().__init__(parent)
        self.session, self._on_select, self._context_menu = session, on_select, context_menu
        ttk.Label(self, text="Session").pack(anchor="w", padx=6, pady=(4, 2))
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(body, show="tree", selectmode="browse", style="Session.Treeview")
        self.tree.bind("<<ThemeChanged>>", lambda e: self.apply_layout())
        self.apply_layout()
        scroll = ttk.Scrollbar(body, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._on_select(self.selected_block()))
        self.tree.bind("<Button-3>", self._popup)
        self.tree.bind("<Delete>", lambda e: self._delete())
        self.empty = ttk.Label(self, text="No data loaded.\nFile ▸ Open job or file…  (Ctrl+O)",
                               foreground=theme.color("muted"), justify="center")

    def apply_layout(self) -> None:
        """Rows are always expanded summaries, so drop the expand/collapse arrow (sv-ttk draws it
        pointing 'closed' even for open rows)."""
        style = ttk.Style(self)

        def strip(layout):
            return [(name, {**opts, **({"children": strip(opts["children"])} if "children" in opts else {})})
                    for name, opts in layout if name != "Treeitem.indicator"]

        style.layout("Session.Treeview.Item", strip(style.layout("Treeview.Item")))

    # ------------------------------------------------------------------ content
    def refresh(self) -> None:
        keep = self.selected_block()
        self.tree.delete(*self.tree.get_children())
        groups = {}
        for bid, ds in sorted(self.session.datasets.items()):
            groups.setdefault(ds.kind, []).append((bid, ds))
        order = [KINDS[k] for k in KINDS] + ["Data"]
        for kind in sorted(groups, key=lambda k: order.index(k) if k in order else len(order)):
            members = groups[kind]
            name = kind if kind in ("Data", "cif_pets", "Reflection profiles", "Rocking curves") else kind + "s"
            group = self.tree.insert("", "end", iid=f"g:{kind}", text=f"{name} ({len(members)})", open=True)
            for bid, ds in members:
                top = self.tree.insert(group, "end", iid=f"b{bid}", text=ds.label(), open=True)
                for key, text in _node_texts(ds):
                    self.tree.insert(top, "end", iid=f"b{bid}/{key}", text=text)
        if keep in self.session.datasets:
            self.select_block(keep)
        if self.session.datasets:
            self.empty.place_forget()
        else:
            self.empty.place(relx=0.5, rely=0.4, anchor="center")

    def selected_block(self) -> Optional[int]:
        sel = self.tree.selection()
        return int(sel[0].split("/")[0][1:]) if sel and sel[0].startswith("b") else None

    def select_block(self, bid: int) -> None:
        iid = f"b{bid}"
        if self.tree.exists(iid):
            self.tree.selection_set(iid)
            self.tree.see(iid)

    # ------------------------------------------------------------------ interaction
    def _popup(self, event) -> None:
        iid = self.tree.identify_row(event.y)
        if not iid or self._context_menu is None:
            return
        self.tree.selection_set(iid)
        if self.selected_block() is None:                  # a group row
            return
        menu = tk.Menu(self, tearoff=False)
        self._context_menu(menu, self.selected_block())
        menu.tk_popup(event.x_root, event.y_root)

    def _delete(self) -> None:
        bid = self.selected_block()
        if bid is not None:
            self.session.remove(bid)
