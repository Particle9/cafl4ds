# API reference

This page is generated **automatically from your code's docstrings** by [mkdocstrings](https://mkdocstrings.github.io/).
At build time it reads your package's source with [Griffe](https://mkdocstrings.github.io/griffe/), parses the
docstrings, and renders typed, cross-linked API docs — so the reference never drifts from the code as long as your
docstrings are accurate. This project configures the **Google docstring style** (`docstring_style = "google"` in
`zensical.toml`).

## Writing docstrings mkdocstrings can render

Write Google-style docstrings — a one-line summary, then `Args:` / `Returns:` / `Raises:` sections. mkdocstrings parses
these into structured API docs:

```python
class Repeat(Transform):
    """Repeats the text a fixed number of times.

    Args:
        times: How many space-separated copies to emit.

    Returns:
        The input repeated ``times`` times, joined by spaces.
    """

    def __init__(self, times: int = 2) -> None:
        self.times = times
```

Type hints are picked up automatically, so you don't repeat types in the docstring.

## Documenting a new module

You don't have to: every module in the `cafl4ds` package gets its own page under *API reference* automatically
(Zensical's `api-autonav`, configured in `zensical.toml`), rendered by mkdocstrings. Add a module, write its docstrings,
rebuild.

To embed a single object on any other page, use a mkdocstrings **identifier block** — three colons followed by the
dotted import path:

```text
::: cafl4ds.pipeline.Pipeline
    options:
      show_root_heading: true   # render a heading for the object
      show_source: true         # include a collapsible "source" view
```

The shipped example module threads a starting message through an ordered list of transforms:

```mermaid
flowchart LR
    M["message: str"] --> P["Pipeline.run()"]
    P --> U["Upper"]
    U --> R["Repeat(times)"]
    R --> O["result: str"]
```

Its reference lives on the [`pipeline`](api/cafl4ds/pipeline.md) page.

## If your API docs don't appear

mkdocstrings has to *find* the module before it can document it, so a missing page or block usually means a lookup
problem. Check that: the dotted path is correct (`cafl4ds.module`, not a file path); the module lives inside the
`cafl4ds` package (only that package is auto-documented); and the file parses cleanly. For compiled or dynamically built
objects Griffe falls back to importing them, so also make sure the docs environment is synced (`uv sync` before
`uv run poe docs`). Build with `uv run poe docs --strict` to fail on mkdocstrings' import warnings. See the
[mkdocstrings docs](https://mkdocstrings.github.io/python/) for the full option list.
