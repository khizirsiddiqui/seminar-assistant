# Getting started

## Prerequisites

- Python 3.10+ (the project venv at `.venv` uses 3.14)
- An OpenAI-compatible API endpoint (e.g. OpenAI, or a local OpenAI-compatible server)

## Installation

```bash
# Create and activate a virtualenv (or use the existing .venv)
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Configuration

Copy the example environment file and fill in your values:

```bash
cp .env.example .env
```

| Variable | Default | Description |
|---|---|---|
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Base URL of the OpenAI-compatible API. |
| `LLM_API_KEY` | *(empty)* | API key (required for real LLM calls). |
| `LLM_MODEL` | `gpt-4o-mini` | Model used for parsing and preparation. |
| `ARXIV_TIMEOUT_SECONDS` | `20` | HTTP timeout for arXiv/article requests. |

`.env` is gitignored; `.env.example` is the reference for the expected keys.

## Settings UI

The same settings can be edited at runtime from `/settings`: base URL, API key, model (with a "List models" picker and a "Test connection" button), and the arXiv timeout. Values saved there are written to `data/settings.json` (mode `0600`, gitignored) and take effect immediately.

Precedence, highest first: real environment variables → `.env` → saved `data/settings.json` → defaults. Fields overridden by the environment or `.env` are shown read-only on the settings page.

## Running the app

```bash
# From the repo root (prefer .venv/bin/python over system python)
.venv/bin/python -m uvicorn app.main:app --reload
```

Then open <http://127.0.0.1:8000/>.

For containers, see [docker.md](docker.md). For how the pipeline works, see [architecture.md](architecture.md).

Related: [development.md](development.md) · [index.md](index.md)
