# Architecture

High-level flow: **parse → generate (.ics) → prepare (per-paper guide)**.

```
index (/) → POST /parse → /confirm/{sid}
/confirm → POST /generate/{sid} → /session/{sid}
/session/{sid} → POST /prepare/{sid}/{row}/generate → /prepare/{sid}/{row}
```

## Pipeline

1. **Parse** — an uploaded file or pasted text is converted to text (`app/extract.py`, `app/document_parser.py`) and sent to the LLM in JSON mode (`app/llm.py::parse_schedule`). The parsed rows are persisted.
2. **Generate** — the user selects rows; `app/ics.py::build_calendar` groups same-date rows into one `.ics` VEVENT. The selection and calendar are saved.
3. **Prepare** — a background thread resolves the paper (arXiv search or direct URL), downloads/truncates the paper text, and:
   - asks the LLM for section titles,
   - appends two fixed sections (`Questions Worth Asking the Speaker`, `Key Take-Away`),
   - generates the AI sections concurrently (`ThreadPoolExecutor(max_workers=4)`),
   - writes one closing request that produces the fixed sections and the executive briefing,
   - saves each section individually and marks the state `complete` when done.

## Preparation state machine

Generation state lives in `preparation/<row_index>.state.json` under the session directory and supports four statuses:

- `running` — sections are being generated.
- `paused` — the user asked to pause; in-flight workers finish and save, not-yet-started workers skip before calling the LLM.
- `complete` — every section plus the closing request is saved and the final guide record is written.
- `error` — a failure was caught and stored with a user-facing `error` message.

Bookkeeping fields:

- `section_done` — one boolean per section, including the two fixed ones. Resume skips entries that are already `True`; the two fixed entries are set together by the closing request.
- `completed_requests` — `1 + done AI sections + 1 if the closing request is done`.
- `total_requests` — `1 + len(section_titles) + 1` (titles + AI sections + closing).

Resume flips the status back to `running` on a new thread that reuses `section_done`. Regenerate clears cached preparation and sections when the state is terminal. The prepare page polls `/prepare/{sid}/{row}` with a full page reload every 1s while running or paused.

## Concurrency

- `_active_generations` + `_active_generations_lock` prevent duplicating a preparation thread per `(sid, row_index)`.
- `_preparation_state_locks` is a per-`(sid, row_index)` lock. All state read-modify-save operations (including pause/resume endpoints and `_mark_section_done`) hold it; it is never held during LLM calls.
- A local `tokens_lock` guards the shared token accumulator when multiple section workers report usage.
- `storage.save_section` writes index-named files (`0.json`, `1.json`, …) which are safe for concurrent writers; `storage.save_generation_state` relies on the per-run lock for same-file writes.
- Background preparation runs in a daemon thread; tests poll persisted state rather than waiting on the thread object.

## LLM usage

- All LLM calls use an OpenAI-compatible client with `response_format={"type": "json_object"}`.
- Token usage is reported through a `threading.local` callback (`llm.set_usage_callback` / `clear_usage_callback`). Worker threads must set/clear the callback themselves because `_usage_state` is thread-local.
- Preparation calls share `PREPARATION_COMMON_PROMPT` + paper text as a common prefix; only the trailing task prompt varies (keeps provider prompt-prefix caches reusable).
- arXiv lookups and fetches retry with backoff and surface friendly messages ("not a readable PDF") rather than raw tracebacks. Paper text is truncated to `PDF_TEXT_LIMIT = 100_000` characters (`app/arxiv.py`).

## Chat about the paper

The chat dock on the preparation page answers follow-up questions with a selectable context: the saved paper text, the generated summary, and up to five links you add (`MAX_CHAT_LINKS = 5`). Each added link is fetched, converted to text and truncated to `LINK_TEXT_LIMIT = 20_000` characters. The paper text is persisted as `<row>.paper.txt` so chat works without re-downloading; the conversation and links are stored in `<row>.chat.json`. Regenerating the guide starts fresh. State changes are guarded by a per-`(sid, row)` chat lock.

## Rendering

`render_markdown` in `app/main.py` converts Markdown and sanitizes it with `bleach` (allowed tags/attrs/protocols; fenced code + sane lists). It is registered as the Jinja `markdown` filter. The allowlist permits `h4`–`h6`, links, lists, blockquotes and code — no tables or images — and the LLM prompt guidance matches it (no headings above level 4, no tables/images/LaTeX).

Templates expect `request` in context (Starlette/FastAPI style) and rely on `303` redirects for POST actions. User-facing failures are rendered with `error.html` (statuses such as `404`, `422`, `502`).

## Tech stack

- **Web**: FastAPI + Uvicorn, Jinja2 server-rendered templates
- **Documents**: PyMuPDF (PDF → Markdown), trafilatura (HTML → Markdown)
- **LLM**: `openai` client against any OpenAI-compatible API
- **Calendar**: `icalendar`
- **Config**: `pydantic-settings`
- **Markdown**: `markdown` + `bleach`
- **HTTP**: `httpx`
- **Tests**: `pytest`

Related: [storage.md](storage.md) · [features.md](features.md) · [index.md](index.md)
