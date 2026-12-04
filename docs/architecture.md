# Architecture

High-level flow: **parse → generate (.ics) → prepare (per-paper guide)**.

```
index (/) → POST /parse → /confirm/{sid}
/confirm → POST /generate/{sid} → /session/{sid}
/session/{sid} → POST /prepare/{sid}/{row}/generate → /prepare/{sid}/{row}
/prepare/{sid}/{row} → POST /prepare/{sid}/{row}/parts/{key}  (one missing part, on request)
```

## Pipeline

1. **Parse** — an uploaded file or pasted text is converted to text (`app/extract.py`, `app/document_parser.py`) and sent to the LLM in JSON mode (`app/llm.py::parse_schedule`). The parsed rows are persisted.
2. **Generate** — the user selects rows; `app/ics.py::build_calendar` groups same-date rows into one `.ics` VEVENT. The selection and calendar are saved.
3. **Prepare** — a background thread resolves the paper (arXiv search or direct URL), fetches its raw sources, and:
   - for arXiv papers, reads the LaTeX e-print (main file with `\input`s inlined, comments and `\iffalse` blocks dropped, user macros expanded, appendices kept; `app/document_parser.py::latex_to_markdown`), falling back to the PDF; also fetches the version history (OAI-PMH `arXivRaw`),
   - looks up an OpenReview forum (a link in the query, paper URL or arXiv comments, else a title search) and fetches its reviews, author responses and meta-reviews; without access it records why and continues,
   - asks the LLM for section titles,
   - appends two fixed sections (`Questions Worth Asking the Speaker`, `Key Take-Away`),
   - generates the AI sections concurrently (`ThreadPoolExecutor(max_workers=4)`),
   - writes one closing request that produces the fixed sections and the executive briefing. The questions are **plain-language** questions a non-specialist could comfortably ask (a Markdown list); they deliberately avoid a referee tone, which suits a student seminar,
   - saves each section individually and marks the state `complete` when done.
4. **Missing parts (on request)** — any piece of a guide that is missing gets a **Generate** button that makes only that piece. See [Parts generated on request](#parts-generated-on-request).

## State machines

All vocabulary, legal transitions, run registration, reconciliation and read models live in `app/state.py`. Routes and templates consume its derived fields instead of re-deriving facts from file checks and status strings.

Persisted values are frozen:

- generation `status`: `running`, `paused`, `complete`, `error`
- session stage: `parsed` / `generated` (the existence of `selected.json`)

Everything else is derived. The generation transition table is documented in that module's docstring; events are `start`, `pause`, `resume`, `complete`, `fail`, `interrupt`, `clear`, and any pair not in the table raises `InvalidTransition`, whose message is user-facing (rendered as a `409`).

Generation state lives in `preparation/<row_index>.state.json`:

- `status` — `running` while sections are generated; `paused` when the user asks to pause (in-flight workers finish and save, not-yet-started workers skip before calling the LLM); `complete` once the final record is written; `error` with a user-facing `error` message.
- `run_id` — set when a worker claims the guide; a persisted `running` state whose `run_id` has no live worker is reconciled to `paused` + `interrupted` so a restart cannot leave the page spinning forever.
- `interrupted` — set by that reconciliation. An interrupted guide is not "active": it offers resume, regenerate and clear.
- `phase` — `resolving`, `titles`, `sections`, `finishing`; drives the status line label.

Bookkeeping fields:

- `section_done` — one boolean per section, including the two fixed ones. Resume skips entries that are already `True`; the two fixed entries are set together by the closing request. Legacy `completed_sections` migrates on first read.
- `completed_requests` — `1 + done AI sections + 1 if the closing request is done` (`state.completed_requests`).
- `total_requests` — `1 + len(section_titles) + 1` (titles + AI sections + closing; `state.total_requests`).
- Older states may still carry `claims_done` / `quote_verification`; they are ignored.

Guide display status is derived with a fixed precedence: final `<row>.json` → `generated`; `error` → `failed`; `running`/`paused` → `interrupted` when flagged, else `fetching`/`paused`; `complete` without a final record or orphaned section files → `partial`; otherwise `pending`.

Resume flips the status back to `running` on a new thread that reuses `section_done`. Regenerate clears cached preparation and sections (and the claim map, critical questions and part jobs) when the state is terminal. The prepare page polls `/prepare/{sid}/{row}/status` every 1s while the guide is active or a part is being generated; the payload's `parts` and `parts_running` are part of its `version`.

## Concurrency

- `app.state._runs` + `_runs_guard` register the live worker per `(sid, row_index)`; the claim happens before any mutation, so a rejected start can never leave `running` with no worker. The registry is in-memory and authoritative for a single-process deployment.
- `app.state._part_runs` (same `_runs_guard`) registers live part jobs as `{key: (run_id, slot)}`. It is separate from `_runs` because `claim_run` treats a registered key whose guide is complete as stale; `claim_run`, `begin_generation`, `resume` and `clear` refuse while a part is registered. `begin_part` writes the job's `running` record, and `reconcile_parts` reads the records, while holding `_runs_guard`, so a registered job is never seen without its record.
- `app.state.inputs_lock_for` is a per-guide single-flight lock for rebuilding a guide's inputs; it is held during network I/O, so it is separate from `lock_for`.
- `app.state.lock_for` is a per-`(sid, row_index)` lock. All state read-modify-save operations (including pause/resume endpoints and `_mark_section_done`) hold it; it is never held during LLM calls. Lock order is always `_runs_guard` before `lock_for`.
- A local `tokens_lock` guards the shared token accumulator when multiple section workers report usage.
- `storage.save_section` writes index-named files (`0.json`, `1.json`, …) which are safe for concurrent writers; `storage.save_generation_state` relies on the per-run lock for same-file writes.
- Background preparation runs in a daemon thread; tests poll persisted state rather than waiting on the thread object.

## LLM usage

- All LLM calls use an OpenAI-compatible client with `response_format={"type": "json_object"}`.
- Token usage is reported through a `threading.local` callback (`llm.set_usage_callback` / `clear_usage_callback`). Worker threads must set/clear the callback themselves because `_usage_state` is thread-local.
- Preparation calls share `PREPARATION_COMMON_PROMPT` + paper text as a common prefix; only the trailing task prompt varies (keeps provider prompt-prefix caches reusable). The critical-questions request's claim map and reviewer discussion come after its task prompt for the same reason.
- arXiv lookups and fetches retry with backoff and surface friendly messages ("not a readable PDF") rather than raw tracebacks. arXiv IDs resolve through OAI-PMH (`oaipmh.arxiv.org`); only title searches, and IDs OAI cannot resolve, use the query API (`export.arxiv.org`), which throttles hard. Requests to it are spaced at least `ARXIV_API_MIN_INTERVAL_SECONDS = 3` apart across the process, and a 429 without `Retry-After` backs off 5/10/20/30 s. PDF text is truncated to `PDF_TEXT_LIMIT = 100_000` characters and LaTeX text to `LATEX_TEXT_LIMIT = 200_000` (`app/arxiv.py`); quotes are verified against the untruncated text.

## Parts generated on request

A guide is a set of saved outputs, each made from inputs by one step:

```
source (arXiv id / PDF url) → paper text → section titles → sections + closing (plain questions, take-away, briefing)
paper text → claim map → critical questions
```

`app/parts.py` is the step table. `parts.missing_parts(Snapshot.load(sid, row))` decides, from the saved files only, which parts are missing, in page order:

| Part | Missing when | Made by (`main._PART_MAKERS`) |
|---|---|---|
| `section-<i>` | `section_titles[i]` has no saved section | `llm.generate_preparation_section_content` → `_record_section` |
| `closing` | the questions or take-away section, or the briefing, is missing | `llm.generate_preparation_closing` → `_record_closing` |
| `plain-questions` | the closing exists but the questions section holds old structured questions (or is empty) | `llm.generate_plain_questions`; the old questions move to `<row>.critical.json` first |
| `critical` | no complete critical record and no old structured questions | claim map (reused if saved) → `llm.generate_critical_questions` → `questions.finalize` |

Rules:

- **Nothing that exists is generated again.** A part that is not missing is refused with a `409`; the main run's Resume skips saved sections as before.
- **Missing inputs are rebuilt, not required.** `main._ensure_inputs` re-fetches the paper text from the saved `state.source` with `arxiv.extract_paper` (no LLM call) for guides made before `paper.txt` was saved, and fetches the OpenReview discussion only for `critical` and only if `openreview.json` is missing. It is single-flight per guide.
- **One set of save helpers.** Parts and the main run both save through `_record_section` / `_record_closing`, so `section_done`, `completed_requests` and tokens stay identical whichever path made a piece. `_finish_if_whole` writes the final record and marks a paused, interrupted or failed guide complete once its last piece exists, or refreshes the record of a finished guide.
- **Provenance.** Every generated section and the critical record carry `made_by = {part, prompt, model}`; `prompt` is a short hash of the shared prompt plus the task prompt (`llm.prompt_fingerprint`). A questions section with structured `questions` and no `made_by` is an old one.
- **Jobs.** `state.begin_part` refuses when the part is not missing, its inputs cannot be rebuilt, a generation worker owns the guide (a paused worker may still be finishing in-flight requests), or a running part holds the same `slot` (`closing` and `plain-questions` share `questions`). Job status lives in `<row>.job.<key>.json` (only while running or after a failure) and, for `critical`, in `<row>.critical.json`. A `running` job with no live worker (a restart) becomes a retryable error.
- **Dry run.** `python -m app.parts --report [--data-dir DIR]` lists the missing parts of every saved guide and what generating them costs, without any LLM or network call.

Adding a part: one `Part` in `parts.missing_parts`, a maker in `main._PART_MAKERS` for its `kind`, a prompt key in `llm._PART_PROMPTS`, and a `part_action(key)` placeholder in `templates/prepare.html`. `tests/test_parts_stateful.py` then checks it against the invariants (no output requested twice, bookkeeping matches the files, one button per missing part, guides always finish).

## Critical questions

These are optional and generated on request (the `critical` part); the default questions are the plain ones from the closing request. The critical request (`llm.generate_critical_questions`, prompt `preparation_critical.md`) returns structured questions: a taxonomy `tag` (`assumption`, `baseline`, `generalization`, `mechanism`, `limitation`, `prior-work`), the `claim_ids` it targets, a verbatim `quote` with its `location`, `why_it_matters`, the `decisive_answer` that would change a reader's view and, when the OpenReview discussion has author responses, `beyond_rebuttal`. `app/questions.py`:

- checks each field and records problems in `issues` (unknown tag or claim IDs, missing fields, no `beyond_rebuttal` when rebuttals exist),
- verifies quotes by string match on a normalised form (letters and digits only, bracketed citation markers removed, `...` splits ordered fragments) against the full source text, and separately flags exact matches,
- drops unverified questions from the cards (they stay in the record's `items` with `dropped: true`); when no quote matches, it shows them all with a warning instead,
- `questions.cards` turns the kept items into the guide's critical question cards, shown below the plain questions; `questions.rerender` gives the Markdown used as chat context.

Guides generated before critical questions became optional hold the structured questions inside the questions section (`questions` list); `state.guide_parts` shows those as the critical cards and offers the `plain-questions` part, which moves them to `<row>.critical.json` and writes plain questions in their place.

OpenReview access: the forum search works anonymously, but reading a forum's notes may require a verified client. Set `OPENREVIEW_TOKEN`, or `OPENREVIEW_USERNAME` and `OPENREVIEW_PASSWORD`, in `.env`.

## Chat about the paper

The chat dock on the preparation page answers follow-up questions with a selectable context: the saved paper text, the generated summary, and up to five links you add (`MAX_CHAT_LINKS = 5`). Each added link is fetched, converted to text and truncated to `LINK_TEXT_LIMIT = 20_000` characters. The paper text is persisted as `<row>.paper.txt` so chat works without re-downloading; the conversation and links are stored in `<row>.chat.json`. The generated-summary context includes finished critical questions. Regenerating the guide starts fresh. State changes are guarded by a per-`(sid, row)` chat lock.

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
