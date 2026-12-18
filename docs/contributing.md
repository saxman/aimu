# Contributing

Thanks for considering a contribution.

## Dev setup

Clone and install with all extras:

```bash
git clone https://github.com/saxman/aimu
cd aimu
uv sync --all-extras
```

Use [uv](https://docs.astral.sh/uv/): it is the only installer that gets the full development
environment. `[evals]` (deepeval) and `[hf]` conflict on `click` as published, and the repo's uv
lock carries an override that resolves it. pip ignores that override, so
`pip install -e '.[all,dev,notebooks,docs]'` works but leaves deepeval out, and the DeepEval
adapter tests skip.

For gated HuggingFace models, log in once:

```bash
hf auth login
```

## Run the tests

The default suite is mock-based and needs no backend:

```bash
pytest tests/ --ignore=tests/test_models.py
```

To run against a real backend:

```bash
pytest tests/test_models.py --client=ollama --model=QWEN_3_5_9B
pytest tests/test_models.py --client=anthropic
pytest tests/test_models.py --client=llamacpp --model-path=/path/to/model.gguf
```

See [CLAUDE.md](https://github.com/saxman/aimu/blob/main/CLAUDE.md) for the full list of `--client` options.

## Linting

Ruff is configured in `pyproject.toml` (line length 120):

```bash
ruff check .
ruff format .
```

## Build the docs locally

```bash
pip install -e '.[docs]'
mkdocs serve
```

The site rebuilds on file changes. Browse at `http://127.0.0.1:8000`.

To check for broken links and missing pages:

```bash
mkdocs build --strict
```

## Work on the notebooks

The `notebooks/` collection is authored as plain-text [Quarto](https://quarto.org) `.qmd`
files (markdown with executable `python` cells), *not* `.ipynb` JSON, so they diff cleanly
and are easy to edit or hand to an AI assistant. Install the [Quarto CLI](https://quarto.org/docs/get-started/)
(a standalone binary, e.g. `brew install quarto`) plus the Python toolchain:

```bash
pip install -e '.[notebooks]'    # or: uv sync --extra notebooks — installs jupyter + jupytext
quarto preview notebooks/        # browsable local render of the whole collection
```

`quarto preview`/`render` produce the rendered site; they are **not** how you iterate
cell-by-cell. For interactive execution, pick one:

- **Convert to `.ipynb` (best inline experience).** `python notebooks/convert.py to-ipynb`
  generates local, git-ignored `.ipynb` you open natively in VS Code or Jupyter with inline
  cell execution. `.qmd` stays the source of truth, so after editing a notebook run
  `python notebooks/convert.py to-qmd <stem>` to sync it back (the helper defends against the
  string-source newline mangling noted below).
- **VS Code + Quarto extension.** Runs `.qmd` cells in the Jupyter *Interactive Window* (a side
  panel, not inline). `.vscode/settings.json` pins the `.venv` interpreter and
  `.vscode/extensions.json` recommends the extensions this needs; rebind
  "Quarto: Run Cell" (`Ctrl+Shift+Enter`) to `Shift+Enter` (`when: editorLangId == 'quarto'`)
  for Jupyter muscle memory.
- **JupyterLab via jupytext** (in the `[notebooks]` extra). Run `jupyter lab` and open a `.qmd`
  directly as a native notebook; edits save back to the `.qmd` plain text.

Conventions:

- **Naming.** Kebab-case with a zero-padded ordinal, e.g. `07-agents.qmd`. The number sets
  the reading order (and the sidebar order in `notebooks/_quarto.yml`).
- **Not executed at render time.** `_quarto.yml` sets `execute: eval: false` because most
  notebooks need a live backend (Ollama, a cloud API key, or a GPU) and gracefully skip. Run
  cells yourself against your own backend. To bake real outputs for a cheap (e.g. Ollama-only)
  notebook, set `eval: true` + `freeze: auto` in that notebook's own front matter.
- **Convert an existing `.ipynb`.** `quarto convert` mangles string-typed cell sources, so
  normalize them to line lists first:
  `python -c "import json,sys; nb=json.load(open(sys.argv[1])); [c.__setitem__('source', c['source'].splitlines(keepends=True)) for c in nb['cells'] if isinstance(c['source'],str)]; json.dump(nb, open(sys.argv[1],'w'))" nb.ipynb`
  then `quarto convert nb.ipynb`.

## Coding conventions

- **Plain Python over framework primitives.** No `Runnable` protocol, no `BaseTool`, no LCEL `|`, no Pydantic for tool args. See [design principles](explanation/design-principles.md) for the full list of what's deliberately out of scope.
- **OpenAI message dicts as the only data model.** No `Message` class. Provider-specific formats are adapted at request time, never persisted.
- **Loud failures.** Bad input raises with an actionable message. Silent skips and `try/except: pass` are reviewed carefully.
- **Legibility beats convenience.** AIMU exists to help people explore what models and systems can do, so the question a review asks is: *does this make a model's real behaviour more legible, or does it hide it?* A change that is more convenient but obscures what the model did (a silent fallback, a swallowed capability mismatch, a wrapper that hides the request) is working against the point, however clean it looks.

## Adding a new provider

Write a client module under `aimu/models/providers/` (a flat `providers/<name>.py`, or a `providers/<name>/<modality>.py` subpackage only if the provider ships several standalone modality clients), subclass `BaseModelClient` (or `OpenAICompatClient` for OpenAI-compatible endpoints), wire it into the `ModelClient` factory and `_provider_registry()`, export it from `aimu/models/__init__.py` under a `HAS_*` flag, and mirror it on the async surface.

See [how-to: add or update a provider](how-to/add-new-provider.md) for the full step-by-step, and an existing provider (e.g. `providers/anthropic.py`) for the pattern.

## Adding a new model to an existing provider

For the three **cloud** catalogs (`AnthropicModel`, `OpenAIModel`, `GeminiModel`), add a member with a `ModelSpec(id, tools=..., thinking=..., vision=...)` value directly. For every other (**local-runtime**) catalog, add the model's intrinsic facts to the shared `MODEL_FACTS` table in `aimu/models/_catalog.py` once (skip this if another local-runtime catalog already carries the name), then add `MODEL_NAME = Wire(id)` to the provider's `Model` enum -- capability flags resolve from `MODEL_FACTS` automatically, and an override of an intrinsic flag needs a `why=`. The `TOOL_MODELS` / `THINKING_MODELS` / `VISION_MODELS` lists derive automatically either way. See [how-to: add a new model](how-to/add-new-model.md).

## Pull requests

- One concern per PR. Splitting a refactor across multiple PRs makes review tractable.
- Include or update tests. Each module has a dedicated test file (`tests/test_models_api.py`, `tests/test_tool_decorator.py`, `tests/test_workflow_chain.py`, etc.). Add new behavioural tests next to the existing ones for the surface you're touching.
- Update docs when adding a public API. New `@tool`-decorated function? Add it to `builtin.<group>`. New workflow? Add a tutorial or how-to.
- Run `ruff check .` and `pytest` before pushing.

## Reporting bugs

File an issue with:

- A minimal reproducer (under 20 lines if possible).
- The full traceback.
- AIMU version, Python version, and which provider you were using.

## Questions

Open a GitHub discussion. For Claude Code agents working in this repo, [CLAUDE.md](https://github.com/saxman/aimu/blob/main/CLAUDE.md) is the canonical engineering reference.
