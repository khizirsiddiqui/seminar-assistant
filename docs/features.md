# Features

- **Schedule parsing** — Upload a PDF (extracted with PyMuPDF) or paste raw text; an LLM extracts `date`, `presenter`, `paper title`, and any paper URL into structured rows.
- **Confirm & edit** — Review the parsed rows, correct dates/names/titles, select exactly which sessions go into the calendar.
- **ICS calendar generation** — Generate a downloadable `.ics` calendar. Talks sharing a date are grouped into a single event with each student/paper listed in the description.
- **Per-paper preparation guides** — For each talk, the app resolves the paper (arXiv search or a direct article/PDF URL), downloads and truncates the text, and generates AI sections plus an executive briefing.
- **Pause / resume / regenerate** — Long-running guide generation can be paused, resumed (only unfinished sections are generated), or regenerated from scratch.
- **Ask about the paper** — A chat dock on every preparation page answers follow-up questions using the configured LLM, with selectable context (the paper text, the generated summary, and up to five links you add). The conversation and links are saved per paper; regenerating the guide starts a fresh conversation.
- **Session history** — Past seminars are saved and listed with preparation progress, so you can pick up where you left off.
- **Settings UI** — Configure the LLM base URL, API key and model, list available models, test the connection, and set the arXiv timeout from `/settings` instead of editing `.env`.
- **Markdown rendering** — AI output is rendered as sanitized Markdown (via `bleach`); fenced code and sane lists are supported.

Related: [architecture.md](architecture.md) · [screenshots.md](screenshots.md)
