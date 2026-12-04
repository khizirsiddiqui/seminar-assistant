import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

DATA_DIR = Path("data/sessions")


def _dir(sid: str) -> Path:
    d = DATA_DIR / sid
    if not d.is_dir():
        raise FileNotFoundError(f"session {sid} not found")
    return d


def _write_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def create_session(raw_text: str, venue: str, start_time: str, end_time: str,
                   source_filename: str, course_title: str = "") -> str:
    sid = uuid.uuid4().hex[:12]
    d = DATA_DIR / sid
    d.mkdir(parents=True, exist_ok=False)
    meta = {"id": sid, "created_at": datetime.now(timezone.utc).isoformat(),
            "venue": venue, "start_time": start_time, "end_time": end_time,
            "source_filename": source_filename, "course_title": course_title}
    _write_json(d / "meta.json", meta)
    _write_text(d / "raw.txt", raw_text)
    return sid


def save_parsed(sid: str, rows: list[dict]) -> None:
    _write_json(_dir(sid) / "parsed.json", rows)


def load_parsed(sid: str) -> list[dict]:
    return json.loads((_dir(sid) / "parsed.json").read_text())


def save_selection(sid: str, rows: list[dict]) -> None:
    _write_json(_dir(sid) / "selected.json", rows)


def load_selection(sid: str) -> list[dict]:
    return json.loads((_dir(sid) / "selected.json").read_text())


def save_ics(sid: str, ics_text: str) -> None:
    _write_text(_dir(sid) / "calendar.ics", ics_text)


def load_ics(sid: str) -> str:
    return (_dir(sid) / "calendar.ics").read_text()


def save_preparation(sid: str, row_index: int, preparation: dict) -> None:
    prep_dir = _dir(sid) / "preparation"
    prep_dir.mkdir(parents=True, exist_ok=True)
    _write_json(prep_dir / f"{row_index}.json", preparation)


def load_preparation(sid: str, row_index: int) -> dict | None:
    prep_file = _dir(sid) / "preparation" / f"{row_index}.json"
    if not prep_file.is_file():
        return None
    return json.loads(prep_file.read_text())


def clear_preparation(sid: str, row_index: int) -> None:
    prep_file = _dir(sid) / "preparation" / f"{row_index}.json"
    if prep_file.is_file():
        prep_file.unlink()


def _preparation_dir(sid: str, row_index: int) -> Path:
    prep_dir = _dir(sid) / "preparation"
    prep_dir.mkdir(parents=True, exist_ok=True)
    return prep_dir


def save_generation_state(sid: str, row_index: int, state: dict) -> None:
    state_file = _preparation_dir(sid, row_index) / f"{row_index}.state.json"
    _write_json(state_file, state)


def load_generation_state(sid: str, row_index: int) -> dict | None:
    state_file = _dir(sid) / "preparation" / f"{row_index}.state.json"
    if not state_file.is_file():
        return None
    return json.loads(state_file.read_text())


def save_section(sid: str, row_index: int, section_index: int, section: dict) -> None:
    sections_dir = _preparation_dir(sid, row_index) / f"{row_index}.sections"
    sections_dir.mkdir(parents=True, exist_ok=True)
    _write_json(sections_dir / f"{section_index}.json", section)


def load_indexed_sections(sid: str, row_index: int) -> dict[int, dict]:
    """Saved sections keyed by their file index (``section_done`` position)."""
    sections_dir = _dir(sid) / "preparation" / f"{row_index}.sections"
    if not sections_dir.is_dir():
        return {}
    return {int(p.stem): json.loads(p.read_text())
            for p in sections_dir.glob("*.json") if p.stem.isdigit()}


def load_sections(sid: str, row_index: int) -> list[dict]:
    sections_dir = _dir(sid) / "preparation" / f"{row_index}.sections"
    if not sections_dir.is_dir():
        return []
    files = sorted(sections_dir.glob("*.json"), key=lambda p: int(p.stem))
    return [json.loads(p.read_text()) for p in files]


def clear_sections(sid: str, row_index: int) -> None:
    sections_dir = _dir(sid) / "preparation" / f"{row_index}.sections"
    if sections_dir.is_dir():
        import shutil
        shutil.rmtree(sections_dir)


def save_paper_text(sid: str, row_index: int, text: str) -> None:
    (_preparation_dir(sid, row_index) / f"{row_index}.paper.txt").write_text(
        text, encoding="utf-8")


def load_paper_text(sid: str, row_index: int) -> str | None:
    path = _dir(sid) / "preparation" / f"{row_index}.paper.txt"
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def clear_paper_text(sid: str, row_index: int) -> None:
    path = _dir(sid) / "preparation" / f"{row_index}.paper.txt"
    if path.is_file():
        path.unlink()


def _sources_dir(sid: str, row_index: int) -> Path:
    return _dir(sid) / "preparation" / f"{row_index}.sources"


def save_source_file(sid: str, row_index: int, name: str, data) -> None:
    """Persist one raw source (LaTeX, full text, versions, OpenReview discussion) under
    ``preparation/<row>.sources/``. ``.json`` names are written as JSON, others as text."""
    sources_dir = _preparation_dir(sid, row_index) / f"{row_index}.sources"
    sources_dir.mkdir(parents=True, exist_ok=True)
    if name.endswith(".json"):
        _write_json(sources_dir / name, data)
    else:
        _write_text(sources_dir / name, data)


def load_source_file(sid: str, row_index: int, name: str):
    path = _sources_dir(sid, row_index) / name
    if not path.is_file():
        return None
    if name.endswith(".json"):
        return json.loads(path.read_text())
    return path.read_text(encoding="utf-8")


def clear_sources(sid: str, row_index: int) -> None:
    sources_dir = _sources_dir(sid, row_index)
    if sources_dir.is_dir():
        import shutil
        shutil.rmtree(sources_dir)


def save_claims(sid: str, row_index: int, claims: dict) -> None:
    _write_json(_preparation_dir(sid, row_index) / f"{row_index}.claims.json", claims)


def load_claims(sid: str, row_index: int) -> dict | None:
    path = _dir(sid) / "preparation" / f"{row_index}.claims.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def clear_claims(sid: str, row_index: int) -> None:
    path = _dir(sid) / "preparation" / f"{row_index}.claims.json"
    if path.is_file():
        path.unlink()


def save_critical(sid: str, row_index: int, record: dict) -> None:
    """The on-request critical questions: ``status``, ``error``, ``items``,
    ``verification``, ``tokens`` and timing."""
    _write_json(_preparation_dir(sid, row_index) / f"{row_index}.critical.json", record)


def load_critical(sid: str, row_index: int) -> dict | None:
    path = _dir(sid) / "preparation" / f"{row_index}.critical.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def clear_critical(sid: str, row_index: int) -> None:
    path = _dir(sid) / "preparation" / f"{row_index}.critical.json"
    if path.is_file():
        path.unlink()


# On-request part jobs (``app.parts``). The critical part keeps its status inside its
# content file (``<row>.critical.json``); every other part has a small status file
# ``<row>.job.<key>.json`` that exists only while running or after a failure.

def _job_path(sid: str, row_index: int, key: str) -> Path:
    if key == "critical":
        return _dir(sid) / "preparation" / f"{row_index}.critical.json"
    return _dir(sid) / "preparation" / f"{row_index}.job.{key}.json"


def save_job(sid: str, row_index: int, key: str, record: dict) -> None:
    _preparation_dir(sid, row_index)
    _write_json(_job_path(sid, row_index, key), record)


def load_jobs(sid: str, row_index: int) -> dict[str, dict]:
    """Every part job record for this guide, keyed by part key."""
    prep_dir = _dir(sid) / "preparation"
    jobs = {}
    if not prep_dir.is_dir():
        return jobs
    prefix = f"{row_index}.job."
    for path in prep_dir.glob(f"{row_index}.job.*.json"):
        jobs[path.name[len(prefix):-len(".json")]] = json.loads(path.read_text())
    critical = load_critical(sid, row_index)
    if critical is not None:
        jobs["critical"] = critical
    return jobs


def clear_job(sid: str, row_index: int, key: str) -> None:
    path = _job_path(sid, row_index, key)
    if path.is_file():
        path.unlink()


def clear_jobs(sid: str, row_index: int) -> None:
    """Remove every part job record, including the critical questions."""
    prep_dir = _dir(sid) / "preparation"
    if prep_dir.is_dir():
        for path in prep_dir.glob(f"{row_index}.job.*.json"):
            path.unlink()
    clear_critical(sid, row_index)


def save_chat(sid: str, row_index: int, chat: dict) -> None:
    _write_json(_preparation_dir(sid, row_index) / f"{row_index}.chat.json", chat)


def load_chat(sid: str, row_index: int) -> dict:
    path = _dir(sid) / "preparation" / f"{row_index}.chat.json"
    data = json.loads(path.read_text()) if path.is_file() else {}
    return {"messages": data.get("messages") or [], "links": data.get("links") or []}


def clear_chat(sid: str, row_index: int) -> None:
    path = _dir(sid) / "preparation" / f"{row_index}.chat.json"
    if path.is_file():
        path.unlink()


def clear_generation_state(sid: str, row_index: int) -> None:
    state_file = _dir(sid) / "preparation" / f"{row_index}.state.json"
    if state_file.is_file():
        state_file.unlink()


def get_session(sid: str) -> dict:
    return json.loads((_dir(sid) / "meta.json").read_text())


def update_session_meta(sid: str, **fields) -> None:
    meta = get_session(sid)
    meta.update(fields)
    _write_json(_dir(sid) / "meta.json", meta)


def list_sessions() -> list[str]:
    if not DATA_DIR.is_dir():
        return []
    return sorted((p.name for p in DATA_DIR.iterdir() if p.is_dir()), reverse=True)


def has_selection(sid: str) -> bool:
    return (_dir(sid) / "selected.json").exists()


def delete_session(sid: str) -> None:
    import shutil
    shutil.rmtree(_dir(sid))
