# Adding a tool

A tool is **one parameter dataclass + one function**. The same definition produces the CLI command, the GUI
form and menu entry, validation, and the "copy as command" line.

```python
# mypackage/tools.py
from pathlib import Path
from typing import Literal
from dynrocked.tools import param, params, tool, ToolResult, ToolError, job_dataset, job_file

@params
class SmoothParams:
    block: int | None = param(None, label="Job", kind="block")             # which loaded block (None = first JANA job)
    window: int = param(5, label="Moving average", unit="frames", min=1, max=99,
                        help="number of frames averaged")
    mode: Literal["mean", "median"] = param("mean", label="Method")        # Literal -> choices / dropdown
    output: Path | None = param(None, label="Output", kind="file_out", short="o")
    # no default -> required;  bool -> --flag/--no-flag;  list[...] -> several values;  positional=True -> no option name

@tool("smooth", params=SmoothParams, group="jana", category="JANA jobs", title="Smooth orientation")
def smooth(session, p: SmoothParams) -> ToolResult:
    """Smooth alpha/beta with a moving average."""                         # first docstring line = CLI help
    ds = job_dataset(session, p.block)                                     # the loaded JANA job (ToolError if none)
    m42 = job_file(ds, ".m42")                                             # other job files: change the extension
    new = my_pure_operation(ds, p.window, p.mode)                          # logic lives in dynrocked.ops, not here
    session.replace(ds.block_id, new)                                      # or session.add(new) for a new block
    return ToolResult(text="done", data={"frames": len(new.frames)}, blocks=[ds.block_id])
```

Rules
- Tools never print, prompt or import a GUI toolkit; report through `ToolResult` (and `logging`).
- Raise `ToolError("message")` for user mistakes; the CLI shows it without traceback (exit code 1).
- Put the real algorithm in a pure function (`dynrocked.ops`), so scripts and tests can call it directly.
- Types allowed in `params`: `int float str bool Path`, `Literal[...]`, `X | None`, `list[X]`.
- `inputs=False` for tools that need no loaded data (then positional parameters are allowed).
- Tools that change job files write only when a `bool` parameter of `kind="apply"` is True (CLI `--apply`;
  in the GUI it is the Apply button) and keep the old file as `.bak` (`dynrocked.ops.jana_jobs.write_with_backup`).
- A `bool` parameter of `kind="action"` is a second task of the same tool: the CLI shows it as a flag
  (`--load`), the GUI as an extra button labelled with the parameter's label, which runs the tool with that
  parameter True (example: `rocking simulate`, "Read .allint files as block").
- A tool that loads data adds a block with `session.add(...)` and returns its id in `ToolResult(blocks=[...])`;
  the GUI selects it (and opens a profile plot when the block has reflection profiles).

## Where the tool appears (optional)
- `formats=("jana",)`: the right-click menu of loaded blocks of these source formats offers the tool, opened for
  that block (`jana`, `pets2`, `cif_pets`, `rprof`, `rocking`). Tools without `formats` are only in the Tools menu.
- `gui=False`: command line only (hidden in the Tools menu), e.g. the `physics` commands, which the GUI has as
  calculators in its Physics tab.
- `run_label="Write JANA job"`: text of the dialog's main button (default "Run").
- For PETS2 jobs, `dynrocked.tools.pets_dataset(session, block)` returns the loaded *.pts2 block (ToolError if none).

## GUI hooks (optional, the command line ignores them)
- `prefill=f(session, block) -> dict`: form values taken from the loaded job (e.g. a default output file name).
- `direct=f(session, block) -> bool`: True runs the tool at once, without the form (e.g. when all files exist).
- `preview=f(session, params) -> Preview(text, draw, can_apply, confirm)`: a dialog that updates text and figure
  while the parameters change and offers Apply (needs the `kind="apply"` parameter).

## Registering
- Built-in: put the module in `dynrocked/tools/builtin/` and import it in `builtin/__init__.py`.
- Separate package (your other tools): declare an entry point; `pip install` is all that is needed.
  ```toml
  [project.entry-points."dynrocked.tools"]
  mytools = "mypackage.tools"        # importing the module registers its @tool functions
  ```
  Alternatively point to a callable that returns a list of `ToolSpec` objects.
  A tool that fails to import is logged and skipped; it cannot break `dynrocked`.

Usage afterwards: `dynrocked jana smooth Job.m40 --window 7 -o out.cif_pets`, `dynrocked jana smooth -h`, `dynrocked tools`.
