# Seminar Assistant

Turn a seminar schedule into an ICS calendar and AI-generated per-paper reading guides. Upload or paste a schedule, review the parsed sessions, download a calendar, and generate a preparation guide for every talk — including the questions you might want to ask the speaker.

Built with **FastAPI**, server-rendered **Jinja2** templates, and flat-file JSON storage (no database). All LLM calls go through an OpenAI-compatible HTTP API.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then add your LLM_API_KEY
.venv/bin/python -m uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000/>. Requires Python 3.10+ and an OpenAI-compatible endpoint.

## Docker

```bash
docker run --rm -p 8000:8000 --env-file .env \
  -v "$PWD/data:/srv/data" \
  ghcr.io/khizirsiddiqui/seminar-assistant:latest
```

Or `docker compose up --build` for a local build.

## Documentation

| Page | Contents |
|---|---|
| [docs/index.md](docs/index.md) | Documentation home. |
| [Features](docs/features.md) | What the app does. |
| [Screenshots](docs/screenshots.md) | Every screen. |
| [Getting started](docs/getting-started.md) | Install, configure, run. |
| [Docker](docs/docker.md) | Images, tags, compose, registry auth. |
| [Architecture](docs/architecture.md) | Pipeline, state machine, concurrency, tech stack. |
| [Storage](docs/storage.md) | On-disk JSON layout. |
| [Development](docs/development.md) | Layout, commands, tests. |

## Disclaimer

A personal project, not affiliated with any university or seminar series. LLM-generated content is for educational purposes only and may be inaccurate — always verify against primary sources. This project is a pure vibe-code.
