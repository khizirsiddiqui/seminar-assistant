# Docker

## Build locally

```bash
docker build -t seminar-assistant .
```

Add `--platform linux/arm64` on Apple Silicon if you want to match the published arm64 image. The image runs `uvicorn app.main:app --host 0.0.0.0 --port 8000` as a non-root `appuser` with working directory `/srv`; it copies only `app/` and `templates/` (plus `requirements.txt`), so `docs/`, `tests/` and the README never enter the image.

## Compose

`compose.yaml` builds the local image, publishes port 8000, loads `.env` via `env_file`, and bind-mounts `./data` plus `./.env` (read-only) so the app can read the same config file:

```bash
docker compose up --build
```

## Prebuilt image

Multi-arch images (`linux/amd64`, `linux/arm64`) are published to GitHub Container Registry by `.github/workflows/docker-publish.yml` on every push to `main` and on `v*` git tags:

```bash
docker pull ghcr.io/khizirsiddiqui/seminar-assistant:latest

docker run --rm -p 8000:8000 \
  --env-file .env \
  -v "$PWD/data:/srv/data" \
  ghcr.io/khizirsiddiqui/seminar-assistant:latest
```

| Tag | Source |
|---|---|
| `latest` | newest push to `main` (also newest `v*` tag) |
| `sha-xxxxxxx` | every `main` commit |
| `1.2.3`, `1.2` | git tag `v1.2.3` |

Mounting `./data` keeps sessions and the saved settings file (`data/settings.json`) between runs; `--env-file .env` supplies the LLM settings. Pulls need no authentication. If you ever make the package private (**Packages → seminar-assistant → Package settings → Change visibility**), log in first with a token carrying `read:packages`:

```bash
echo "$GH_TOKEN" | docker login ghcr.io -u khizirsiddiqui --password-stdin
```

The `test` job in the same workflow runs `python -m pytest tests -q` on Python 3.12 before the image is built and pushed.

Related: [getting-started.md](getting-started.md) · [development.md](development.md)
