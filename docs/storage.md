# Storage

All data is stored as JSON files under `data/sessions/<sid>/` — there is no database. Each session gets a 12-hex directory (the first 12 characters of a UUID4 hex string). `data/` is gitignored.

## Per-session files

| File | Contents |
|---|---|
| `meta.json` | `id`, `created_at` (UTC ISO-8601), `venue`, `start_time`, `end_time`, `source_filename`, `course_title`. |
| `raw.txt` | The original uploaded/pasted schedule text. |
| `parsed.json` | Rows returned by the LLM: `date`, `presenter`, `title`, and optional paper URL. |
| `selected.json` | The subset of rows the user selected for the calendar. Its presence marks the session as "generated". |
| `calendar.ics` | The generated ICS document. |

## Preparation files

Inside `preparation/`:

| Path | Contents |
|---|---|
| `<row>.state.json` | Generation state: `status`, `run_id`, `interrupted`, `phase`, `section_titles`, `section_done`, `claims_done`, `completed_requests`, `total_requests`, `quote_verification`, `error`. |
| `<row>.sections/<i>.json` | One file per generated section, index-named and safe for concurrent writers. The questions section also holds the structured `questions` with their verification results. |
| `<row>.claims.json` | The claim–evidence map (`claims`, each with `quote_verified`) and its `verification` summary. |
| `<row>.sources/` | Raw sources: `text.txt` (full untruncated text used for quote checks), `source.tex` (flattened LaTeX), `versions.json` (arXiv version history and comments), `openreview.json` (reviews, author responses, meta-reviews, or why they were unavailable). |
| `<row>.json` | The final preparation guide, written when generation completes; includes `quote_verification`. |
| `<row>.paper.txt` | Persisted paper text, reused as chat context. |
| `<row>.chat.json` | Chat record with `messages` and `links`. |

## Write safety

All writes use a temp-file-then-replace atomic pattern (`storage._write_json` for JSON, `storage._write_text` for text): the payload is written to a sibling `.tmp` file and then `Path.replace`d over the target, so a crash cannot leave a half-written document. `selected.json` is the stage marker for "calendar generated", so the ICS is written before it. Same-file state writes are serialized by the per-`(sid, row)` preparation lock.

Deleting a session removes the whole directory (`storage.delete_session`), which is why the history page can cleanly drop sessions.

Related: [architecture.md](architecture.md) · [development.md](development.md)
