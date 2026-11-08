# Seminar Assistant documentation

Seminar Assistant turns a seminar schedule into an ICS calendar and AI-generated per-paper reading guides. Upload or paste a schedule, let the LLM extract each session's date, presenter and paper, review the result, generate a calendar, and then build a preparation guide for every talk — including the questions you might want to ask the speaker.

Built with **FastAPI**, server-rendered **Jinja2** templates, and flat-file JSON storage (no database). All LLM calls go through an OpenAI-compatible HTTP API.

## The pipeline

```
index (/) → POST /parse → /confirm/{sid}
/confirm → POST /generate/{sid} → /session/{sid}
/session/{sid} → POST /prepare/{sid}/{row}/generate → /prepare/{sid}/{row}
```

Parse a schedule with an LLM → pick sessions → generate a calendar → generate a per-paper preparation guide. See [architecture.md](architecture.md) for how each step works.

## Documentation

| Page | Contents |
|---|---|
| [features.md](features.md) | What the app does, feature by feature. |
| [screenshots.md](screenshots.md) | Screenshots of every screen. |
| [getting-started.md](getting-started.md) | Prerequisites, installation, configuration, running the app. |
| [docker.md](docker.md) | Local image build, prebuilt GHCR images, compose, tags. |
| [architecture.md](architecture.md) | Pipeline internals, preparation state machine, concurrency, chat, rendering, tech stack. |
| [storage.md](storage.md) | On-disk JSON layout under `data/sessions/`. |
| [development.md](development.md) | Project layout, commands, tests, conventions. |

## Disclaimer

This is a pure personal project and is not affiliated with any university or seminar series. The LLM-generated content is for educational purposes only and may contain inaccuracies. Always verify information from primary sources. This project is a pure vibe-code.
