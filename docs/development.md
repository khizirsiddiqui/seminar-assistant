# Development

## Project layout

| Path | Purpose |
|---|---|
| `app/main.py` | FastAPI app, all routes, background preparation orchestration, concurrency locks, markdown/bleach rendering. |
| `app/llm.py` | All LLM calls, prompt loading, thread-local usage reporting, preparation generators. |
| `app/storage.py` | JSON persistence, session/preparation CRUD, atomic writes. |
| `app/config.py` | `pydantic-settings` `Settings`; `get_settings()` is cached. |
| `app/arxiv.py` | arXiv search, PDF/HTML fetching, paper text extraction. |
| `app/document_parser.py` | PDF → Markdown (PyMuPDF) and HTML → Markdown (trafilatura). |
| `app/extract.py` | Converts an uploaded file/PDF or raw text to Markdown for parsing. |
| `app/ics.py` | Calendar generation. |
| `app/prompts/*.md` | Prompt templates for schedule parsing and every preparation step. |
| `templates/` | Jinja2 server-rendered UI (extends `base.html`, which holds the design tokens and shared components). |
| `docs/` | User documentation and screenshots. |
| `tests/` | pytest suite, one module per feature area; `tests/fixtures/sample.pdf` is a binary fixture. |
| `data/sessions/` | Runtime JSON storage (gitignored; one 12-hex dir per session). |

## Commands

From the repo root (`.venv` is the project virtualenv; `python` may resolve to system Python, prefer `.venv/bin/python`):

```bash
# Install dependencies
.venv/bin/python -m pip install -r requirements.txt

# Run the app (hot reload)
.venv/bin/python -m uvicorn app.main:app --reload

# Run tests
.venv/bin/python -m pytest tests/ -q

# Run one module / one test
.venv/bin/python -m pytest tests/test_prepare.py -q
.venv/bin/python -m pytest tests/test_prepare.py::test_pause_during_generation_resumes_remaining
```

## Tests

The suite uses pytest and covers configuration, ICS generation, storage, parsing/extraction, the LLM layer, routes, history, settings, chat, and the preparation state machine (including concurrent section generation and pause/resume). It currently holds 94 tests across 11 modules; `tests/test_prepare.py` is by far the largest.

Tests run fully offline:

- LLM calls are stubbed by patching `app.llm._client` with a fake returning canned JSON.
- arXiv HTTP is mocked by patching `arxiv.httpx.Client` with a context-manager fake.
- Route tests point `storage.DATA_DIR` at `tmp_path`.
- Redirect assertions use `follow_redirects=False` to check for `303` + `Location`.
- Background-thread tests poll persisted state (`_wait_preparation_done`, `_wait_state_status`) instead of joining the thread.

There is no `conftest.py`, pytest config file, lint config (ruff/black/mypy/pre-commit), or coverage gate.

## Conventions

Coding, concurrency, storage and testing conventions for contributors and coding agents are documented in [`AGENTS.md`](../AGENTS.md) at the repo root. Read it before changing `app/main.py` or `app/llm.py` — it spells out the lock discipline and the thread-local usage callback.

Related: [architecture.md](architecture.md) · [getting-started.md](getting-started.md)
