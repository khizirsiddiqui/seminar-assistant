"""Explicit state machines for sessions and preparation guides.

Persisted values are frozen for backward compatibility: generation status is one of
``running``, ``paused``, ``complete``, ``error``; the session stage is ``parsed`` or
``generated`` (the presence of ``selected.json``). Everything else here is derived.

Generation transition table (the only place these rules live)::

    (None, START)      -> running        begin a guide
    (complete, START)  -> running        regenerate after a finished guide
    (error, START)     -> running        retry after a failure
    (running, PAUSE)   -> paused
    (paused, RESUME)   -> running
    (running, COMPLETE)-> complete
    (running, FAIL)    -> error
    (paused, FAIL)     -> error
    (running, INTERRUPT) -> paused       server restarted mid-run
    (None, CLEAR)      -> None
    (complete, CLEAR)  -> None
    (error, CLEAR)     -> None

Context-sensitive extras: ``START`` from a paused state is legal only when that pause
was produced by ``INTERRUPT`` (restart recovery); ``CLEAR`` from such a state is also
legal. Any other pair raises :class:`InvalidTransition`.

Guide status precedence (first match wins)::

    1. final <row>.json exists                  -> generated
    2. state status error                       -> failed
    3. state status running                     -> interrupted if interrupted else fetching
    4. state status paused                      -> interrupted if interrupted else paused
    5. state status complete without record     -> partial
    6. section files exist                      -> partial
    7. otherwise                                -> pending
"""

import logging
import threading
import uuid
from datetime import datetime
from enum import Enum

from app import llm, questions, storage

logger = logging.getLogger("seminar.state")


class GenerationStatus(str, Enum):
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETE = "complete"
    ERROR = "error"


class GenerationEvent(str, Enum):
    START = "start"
    PAUSE = "pause"
    RESUME = "resume"
    COMPLETE = "complete"
    FAIL = "fail"
    INTERRUPT = "interrupt"
    CLEAR = "clear"


class GuideStatus(str, Enum):
    MISSING = "pending"
    RUNNING = "fetching"
    PAUSED = "paused"
    INTERRUPTED = "interrupted"
    FAILED = "failed"
    PARTIAL = "partial"
    COMPLETE = "generated"


class SessionStage(str, Enum):
    PARSED = "parsed"
    SCHEDULED = "generated"


class GenerationPhase(str, Enum):
    RESOLVING = "resolving"
    TITLES = "titles"
    SECTIONS = "sections"
    FINISHING = "finishing"


class InvalidTransition(Exception):
    """A state change the machine does not allow; the message is user-facing."""


_TRANSITIONS: dict[tuple[GenerationStatus | None, GenerationEvent], GenerationStatus | None] = {
    (None, GenerationEvent.START): GenerationStatus.RUNNING,
    (GenerationStatus.COMPLETE, GenerationEvent.START): GenerationStatus.RUNNING,
    (GenerationStatus.ERROR, GenerationEvent.START): GenerationStatus.RUNNING,
    (GenerationStatus.PAUSED, GenerationEvent.RESUME): GenerationStatus.RUNNING,
    (GenerationStatus.RUNNING, GenerationEvent.PAUSE): GenerationStatus.PAUSED,
    (GenerationStatus.RUNNING, GenerationEvent.COMPLETE): GenerationStatus.COMPLETE,
    (GenerationStatus.RUNNING, GenerationEvent.FAIL): GenerationStatus.ERROR,
    (GenerationStatus.PAUSED, GenerationEvent.FAIL): GenerationStatus.ERROR,
    (GenerationStatus.RUNNING, GenerationEvent.INTERRUPT): GenerationStatus.PAUSED,
    (None, GenerationEvent.CLEAR): None,
    (GenerationStatus.COMPLETE, GenerationEvent.CLEAR): None,
    (GenerationStatus.ERROR, GenerationEvent.CLEAR): None,
}

_FALLBACK_MESSAGES = {
    GenerationEvent.START: "This guide cannot be started right now.",
    GenerationEvent.PAUSE: "This guide is not currently generating, so there is nothing to pause.",
    GenerationEvent.RESUME: "This guide is not paused, so there is nothing to resume.",
    GenerationEvent.CLEAR: "Wait for this guide to finish before clearing it.",
}

_PHASE_LABELS = {
    GenerationPhase.RESOLVING.value: "Looking up the paper",
    GenerationPhase.TITLES.value: "Choosing sections and mapping claims",
    GenerationPhase.SECTIONS.value: "Writing sections",
    GenerationPhase.FINISHING.value: "Finishing up",
}


def _message(current: GenerationStatus | None, event: GenerationEvent) -> str:
    if event is GenerationEvent.START:
        if current is GenerationStatus.RUNNING:
            return "This guide is already generating. Wait for it to finish."
        if current is GenerationStatus.PAUSED:
            return ("This guide is paused. Resume it instead of starting a new generation.")
    return _FALLBACK_MESSAGES.get(event, "This guide cannot change state right now.")


def status_of(state: dict | None) -> GenerationStatus | None:
    if not state:
        return None
    raw = state.get("status")
    if raw is None:
        return None
    try:
        return GenerationStatus(raw)
    except ValueError:
        logger.warning("Unknown generation status %r", raw)
        return None


def phase_of(state: dict | None) -> GenerationPhase | None:
    if not state:
        return None
    raw = state.get("phase")
    if raw is None:
        return None
    try:
        return GenerationPhase(raw)
    except ValueError:
        logger.warning("Unknown generation phase %r", raw)
        return None


def transition(state: dict | None, event: GenerationEvent) -> GenerationStatus | None:
    """Apply one event to the persisted state dict and return the next status."""
    current = status_of(state)
    interrupted = bool(state and state.get("interrupted"))
    if event is GenerationEvent.START and current is GenerationStatus.PAUSED and interrupted:
        return GenerationStatus.RUNNING
    if event is GenerationEvent.CLEAR and current is GenerationStatus.PAUSED and interrupted:
        return None
    try:
        return _TRANSITIONS[(current, event)]
    except KeyError:
        raise InvalidTransition(_message(current, event)) from None


def new_preparation_state(query: str) -> dict:
    return {
        "status": GenerationStatus.RUNNING.value,
        "arxiv_query": query,
        "source": {},
        "section_titles": [],
        "section_done": [],
        "claims_done": False,
        "completed_requests": 0,
        "total_requests": 0,
        "short_briefing": "",
        "prerequisites": "",
        "quote_verification": {},
        "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                   "cached_tokens": 0},
        "duration_seconds": 0,
        "run_id": "",
        "interrupted": False,
        "phase": GenerationPhase.RESOLVING.value,
    }


def normalize_section_done(state: dict, section_count: int) -> list[bool]:
    """Migrate legacy ``completed_sections`` and pad/truncate to ``section_count``."""
    if "section_done" not in state:
        if "completed_sections" in state:
            state["section_done"] = [
                i < state["completed_sections"] for i in range(section_count)
            ]
        else:
            state["section_done"] = [False] * section_count
    done = list(state["section_done"])
    if len(done) != section_count:
        done = (done + [False] * section_count)[:section_count]
    state["section_done"] = done
    state.pop("completed_sections", None)
    return done


def completed_requests(section_done: list[bool], ai_count: int,
                       claims_done: bool = False) -> int:
    """Titles request, plus the claim-map request, plus each finished AI section, plus
    the closing request."""
    return (1 + (1 if claims_done else 0) + sum(section_done[:ai_count])
            + (1 if all(section_done[ai_count:]) else 0))


def total_requests(ai_count: int) -> int:
    """Titles + claim map + one request per AI section + closing."""
    return 1 + 1 + ai_count + 1


def revision(state: dict | None) -> str:
    if state is None:
        return "idle"
    done = sum(1 for flag in state.get("section_done") or [] if flag)
    return (
        f"{state.get('status')}:{state.get('completed_requests', 0)}:"
        f"{state.get('total_requests', 0)}:{done}:"
        f"{len(state.get('section_titles') or [])}:"
        f"{state.get('error') or ''}:{int(bool(state.get('interrupted')))}"
    )


def allowed_actions(state: dict | None, has_content: bool) -> dict[str, bool]:
    status = status_of(state)
    interrupted = bool(state and state.get("interrupted"))
    active = status is GenerationStatus.RUNNING or (
        status is GenerationStatus.PAUSED and not interrupted)
    return {
        "generate": not active and not has_content,
        "regenerate": not active and has_content,
        "pause": status is GenerationStatus.RUNNING,
        "resume": status is GenerationStatus.PAUSED,
        "clear": not active and has_content,
    }


def mark_interrupted(state: dict) -> dict:
    state["status"] = GenerationStatus.PAUSED.value
    state["interrupted"] = True
    state["run_id"] = ""
    return state


def mark_complete(state: dict) -> dict:
    state["status"] = GenerationStatus.COMPLETE.value
    state["interrupted"] = False
    state["run_id"] = ""
    state["phase"] = ""
    return state


def mark_failed(state: dict, message: str) -> dict:
    state["status"] = GenerationStatus.ERROR.value
    state["error"] = message
    state["interrupted"] = False
    state["run_id"] = ""
    state["phase"] = ""
    return state


# --- run registry and locks -------------------------------------------------

# key -> the run_id that owns it. A resumed run must not lose its claim to the
# previous thread's ``finish_run``.
_runs: dict[tuple[str, int], str] = {}
_runs_guard = threading.Lock()
_locks: dict[tuple[str, int], threading.Lock] = {}
_locks_guard = threading.Lock()
_chat_locks: dict[tuple[str, int], threading.Lock] = {}
_chat_locks_guard = threading.Lock()


def lock_for(sid: str, row_index: int) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault((sid, row_index), threading.Lock())


def chat_lock_for(sid: str, row_index: int) -> threading.Lock:
    with _chat_locks_guard:
        return _chat_locks.setdefault((sid, row_index), threading.Lock())


def run_active(sid: str, row_index: int) -> bool:
    with _runs_guard:
        return (sid, row_index) in _runs


def claim_run(sid: str, row_index: int) -> str | None:
    """Register a worker for this guide and stamp a fresh ``run_id``. Lock order:
    ``_runs_guard`` before ``lock_for``, never the reverse."""
    key = (sid, row_index)
    run_id = uuid.uuid4().hex
    with _runs_guard:
        if key in _runs:
            # The previous worker writes its terminal status just before releasing the
            # claim, so a registration that is already finished is stale, not active.
            persisted = storage.load_generation_state(sid, row_index)
            if status_of(persisted) not in (GenerationStatus.COMPLETE,
                                            GenerationStatus.ERROR):
                return None
            del _runs[key]
        _runs[key] = run_id
    try:
        with lock_for(sid, row_index):
            state = storage.load_generation_state(sid, row_index)
            if state is not None:
                state["run_id"] = run_id
                state["interrupted"] = False
                storage.save_generation_state(sid, row_index, state)
        return run_id
    except Exception:
        finish_run(sid, row_index, run_id)
        raise


def begin_generation(sid: str, row_index: int, query: str) -> str | None:
    """Validate the transition (no writes yet), claim the run, then reset data.

    Validating first means a rejected start leaves the persisted state untouched; the
    claim still precedes every mutation, so a started run always has a worker.
    Returns the ``run_id`` the worker must pass back to :func:`finish_run`, or ``None``
    when another worker already owns the guide."""
    with lock_for(sid, row_index):
        transition(storage.load_generation_state(sid, row_index), GenerationEvent.START)
    run_id = claim_run(sid, row_index)
    if run_id is None:
        return None
    try:
        with lock_for(sid, row_index):
            storage.clear_preparation(sid, row_index)
            storage.clear_sections(sid, row_index)
            storage.clear_chat(sid, row_index)
            storage.clear_paper_text(sid, row_index)
            storage.clear_claims(sid, row_index)
            storage.clear_sources(sid, row_index)
            state = new_preparation_state(query)
            state["run_id"] = run_id
            storage.save_generation_state(sid, row_index, state)
        return run_id
    except Exception:
        finish_run(sid, row_index, run_id)
        raise


def finish_run(sid: str, row_index: int, run_id: str | None = None) -> None:
    """Release the claim. With ``run_id``, only release the claim that worker owns, so
    a resumed run is not unregistered by the thread it replaced."""
    key = (sid, row_index)
    with _runs_guard:
        if run_id is None or _runs.get(key) == run_id:
            _runs.pop(key, None)


def reconcile(sid: str, row_index: int) -> dict | None:
    """Turn a persisted ``running`` state with no live worker into ``paused`` +
    ``interrupted``. States without a ``run_id`` were seeded externally and are left
    alone."""
    if run_active(sid, row_index):
        return storage.load_generation_state(sid, row_index)
    with lock_for(sid, row_index):
        state = storage.load_generation_state(sid, row_index)
        if (state is not None
                and status_of(state) is GenerationStatus.RUNNING
                and state.get("run_id")
                and not state.get("interrupted")):
            mark_interrupted(state)
            storage.save_generation_state(sid, row_index, state)
        return state


def _apply(sid: str, row_index: int, event: GenerationEvent) -> dict:
    reconcile(sid, row_index)
    with lock_for(sid, row_index):
        state = storage.load_generation_state(sid, row_index)
        status = transition(state, event)
        state = state if state is not None else new_preparation_state("")
        state["status"] = status.value if status is not None else None
        if event is GenerationEvent.RESUME:
            state["interrupted"] = False
        storage.save_generation_state(sid, row_index, state)
        return state


def pause(sid: str, row_index: int) -> dict:
    return _apply(sid, row_index, GenerationEvent.PAUSE)


def resume(sid: str, row_index: int) -> dict:
    return _apply(sid, row_index, GenerationEvent.RESUME)


def clear(sid: str, row_index: int) -> None:
    reconcile(sid, row_index)
    with lock_for(sid, row_index):
        state = storage.load_generation_state(sid, row_index)
        transition(state, GenerationEvent.CLEAR)
        storage.clear_preparation(sid, row_index)
        storage.clear_sections(sid, row_index)
        storage.clear_generation_state(sid, row_index)
        storage.clear_chat(sid, row_index)
        storage.clear_paper_text(sid, row_index)
        storage.clear_claims(sid, row_index)
        storage.clear_sources(sid, row_index)


def set_phase(sid: str, row_index: int, phase: GenerationPhase) -> None:
    with lock_for(sid, row_index):
        state = storage.load_generation_state(sid, row_index)
        if state is None:
            return
        state["phase"] = phase.value
        storage.save_generation_state(sid, row_index, state)


def forget_session(sid: str) -> None:
    with _runs_guard:
        for key in [key for key in _runs if key[0] == sid]:
            _runs.pop(key, None)
    with _locks_guard:
        for key in [key for key in _locks if key[0] == sid]:
            _locks.pop(key, None)
    with _chat_locks_guard:
        for key in [key for key in _chat_locks if key[0] == sid]:
            _chat_locks.pop(key, None)


# --- derived read models ----------------------------------------------------


def guide_status(sid: str, row_index: int) -> GuideStatus:
    if storage.load_preparation(sid, row_index) is not None:
        return GuideStatus.COMPLETE
    state = storage.load_generation_state(sid, row_index)
    status = status_of(state)
    interrupted = bool(state and state.get("interrupted"))
    if status is GenerationStatus.ERROR:
        return GuideStatus.FAILED
    if status is GenerationStatus.RUNNING:
        # A run with no live worker is what ``reconcile`` turns into paused +
        # interrupted; report it that way without writing, so list views agree with
        # the guide page before it has been opened.
        orphaned = bool(state.get("run_id")) and not run_active(sid, row_index)
        return GuideStatus.INTERRUPTED if interrupted or orphaned else GuideStatus.RUNNING
    if status is GenerationStatus.PAUSED:
        return GuideStatus.INTERRUPTED if interrupted else GuideStatus.PAUSED
    if status is GenerationStatus.COMPLETE:
        return GuideStatus.PARTIAL
    if storage.load_sections(sid, row_index):
        return GuideStatus.PARTIAL
    return GuideStatus.MISSING


def guide_parts(sid: str, row_index: int, guide_sections: list[dict]) -> dict:
    """Split a guide into what the reader needs first and what they read up on.

    ``questions`` is ``None`` until the closing request has written it; otherwise it
    holds the section and, for guides with structured questions, ``cards`` (see
    ``questions.cards``). ``reading`` keeps each AI section's 1-based position, which
    is its ``section-N`` anchor."""
    questions_title, takeaway_title = llm.FIXED_SECTION_TITLES
    by_title = {s.get("title"): s for s in guide_sections}
    q_section = by_title.get(questions_title)
    q_view = None
    if q_section is not None:
        items = q_section.get("questions")
        q_view = {"section": q_section, "cards": None, "flagged": False, "hidden": 0}
        if isinstance(items, list) and items:
            claims = (storage.load_claims(sid, row_index) or {}).get("claims") or []
            q_view.update(questions.cards(items, claims))
        q_view["count"] = len(q_view["cards"]) if q_view["cards"] is not None else None
    reading = [(i, s) for i, s in enumerate(guide_sections, start=1)
               if s.get("title") not in llm.FIXED_SECTION_TITLES]
    return {"questions": q_view, "takeaway": by_title.get(takeaway_title), "reading": reading}


def prepare_view(sid: str, row_index: int) -> dict:
    state = reconcile(sid, row_index)
    sections = storage.load_sections(sid, row_index)
    preparation = storage.load_preparation(sid, row_index)
    has_final = preparation is not None
    has_content = has_final or bool(sections)
    if preparation is None and sections:
        source = state or {}
        preparation = {
            "source": source.get("source") or {},
            "short_briefing": source.get("short_briefing", ""),
            "prerequisites": source.get("prerequisites", ""),
            "sections": sections,
            "tokens": source.get("tokens", {}),
            "duration_seconds": source.get("duration_seconds", 0),
        }

    guide_sections = sections or (preparation or {}).get("sections", [])
    section_titles = list((state or {}).get("section_titles") or [])
    done_titles = [section.get("title") for section in guide_sections]
    status = status_of(state)
    interrupted = bool(state and state.get("interrupted"))
    is_active = status is GenerationStatus.RUNNING or (
        status is GenerationStatus.PAUSED and not interrupted)
    total_sections = max(len((state or {}).get("section_done") or []), len(guide_sections))
    # The bar tracks AI requests (titles + sections + closing), matching the
    # "N of M AI requests complete" copy beside it.
    total_requests = int((state or {}).get("total_requests") or 0)
    completed = int((state or {}).get("completed_requests") or 0)
    progress_percent = round(completed / total_requests * 100) if total_requests else 0

    tokens = (preparation or {}).get("tokens")
    if not tokens:
        tokens = (state or {}).get("tokens")
    duration = (preparation or {}).get("duration_seconds")
    if duration is None:
        duration = (state or {}).get("duration_seconds")

    phase = phase_of(state)
    return {
        **guide_parts(sid, row_index, guide_sections),
        "state": state,
        "sections": sections,
        "preparation": preparation,
        "guide_sections": guide_sections,
        "section_titles": section_titles,
        "done_titles": done_titles,
        "generation_error": (state or {}).get("error")
                            if status is GenerationStatus.ERROR else None,
        "guide_status": guide_status(sid, row_index).value,
        "total_sections": total_sections,
        "is_active": is_active,
        "is_paused": status is GenerationStatus.PAUSED,
        "is_interrupted": interrupted,
        "actions": allowed_actions(state, has_content),
        "progress_percent": progress_percent,
        "tokens": tokens,
        "duration_seconds": duration,
        "phase_label": _PHASE_LABELS.get(phase.value, "Working") if phase else "Working",
    }


def _row_dates(rows: list[dict]) -> list[str]:
    return sorted(r["date"] for r in rows if r.get("date"))


def session_summaries(now: datetime | None = None) -> list[dict]:
    """Session metas with stage, talk/guide counts and date range, upcoming first."""
    now = now or datetime.now()
    summaries = []
    for sid in storage.list_sessions():
        try:
            meta = storage.get_session(sid)
        except FileNotFoundError:
            continue
        generated = storage.has_selection(sid)
        try:
            rows = storage.load_selection(sid) if generated else storage.load_parsed(sid)
        except FileNotFoundError:
            rows = []
        dates = _row_dates(rows)
        start_time = meta.get("start_time") or "00:00"
        end_time = meta.get("end_time") or start_time
        upcoming_dts = []
        for d in dates:
            start_dt = datetime.strptime(f"{d}T{start_time}", "%Y-%m-%dT%H:%M")
            end_dt = datetime.strptime(f"{d}T{end_time}", "%Y-%m-%dT%H:%M")
            if start_dt.date() > now.date() or (
                    start_dt.date() == now.date() and end_dt > now):
                upcoming_dts.append(start_dt)
        meta["next_date"] = (
            min(d.date().isoformat() for d in upcoming_dts) if upcoming_dts else None
        )
        meta["next_at"] = (
            min(upcoming_dts).isoformat(timespec="minutes") if upcoming_dts else None
        )
        meta["status"] = (SessionStage.SCHEDULED.value if generated
                          else SessionStage.PARSED.value)
        meta["talk_count"] = len(rows)
        meta["first_date"] = dates[0] if dates else None
        meta["last_date"] = dates[-1] if dates else None
        prepared_count = preparing_count = failed_count = partial_count = 0
        if generated:
            for index in range(len(rows)):
                status = guide_status(sid, index)
                if status is GuideStatus.COMPLETE:
                    prepared_count += 1
                elif status in (GuideStatus.RUNNING, GuideStatus.PAUSED):
                    preparing_count += 1
                elif status is GuideStatus.FAILED:
                    failed_count += 1
                elif status is GuideStatus.PARTIAL:
                    partial_count += 1
        meta["prepared_count"] = prepared_count
        meta["preparing_count"] = preparing_count
        meta["failed_count"] = failed_count
        meta["partial_count"] = partial_count
        summaries.append(meta)
    upcoming = sorted((m for m in summaries if m["next_at"]),
                      key=lambda m: (m["next_at"], m.get("created_at", "")))
    past = sorted((m for m in summaries if not m["next_at"]),
                  key=lambda m: m.get("created_at", ""), reverse=True)
    return upcoming + past


def _row_states(rows: list[dict], start_time: str, end_time: str,
                now: datetime) -> list[str]:
    past_flags = []
    for row in rows:
        day = row.get("date")
        if not day:
            past_flags.append(True)
            continue
        end_dt = datetime.strptime(f"{day}T{end_time}", "%Y-%m-%dT%H:%M")
        past_flags.append(end_dt <= now)
    future_dates = [row["date"] for row, past in zip(rows, past_flags)
                    if not past and row.get("date")]
    next_date = min(future_dates) if future_dates else None
    states = []
    for row, past in zip(rows, past_flags):
        day = row.get("date")
        if past:
            states.append("past")
        elif day == now.date().isoformat():
            states.append("today")
        elif next_date is not None and day == next_date:
            states.append("next")
        else:
            states.append("upcoming")
    return states


def session_view(sid: str) -> dict:
    meta = storage.get_session(sid)
    generated = storage.has_selection(sid)
    rows = storage.load_selection(sid) if generated else storage.load_parsed(sid)
    status = SessionStage.SCHEDULED.value if generated else SessionStage.PARSED.value

    prepare_statuses = []
    prepared_count = preparing_count = failed_count = partial_count = 0
    if generated:
        for index in range(len(rows)):
            guide = guide_status(sid, index)
            prepare_statuses.append(guide.value)
            if guide is GuideStatus.COMPLETE:
                prepared_count += 1
            elif guide in (GuideStatus.RUNNING, GuideStatus.PAUSED):
                preparing_count += 1
            elif guide is GuideStatus.FAILED:
                failed_count += 1
            elif guide is GuideStatus.PARTIAL:
                partial_count += 1

    now = datetime.now()
    dates = _row_dates(rows)
    start_time = meta.get("start_time") or "00:00"
    end_time = meta.get("end_time") or start_time
    today = now.date().isoformat()
    upcoming = [r["date"] for r in rows if r.get("date", "") >= today]
    next_date = min(upcoming) if upcoming else None
    return {
        "sid": sid,
        "meta": meta,
        "rows": rows,
        "status": status,
        "prepare_statuses": prepare_statuses,
        "prepared_count": prepared_count,
        "preparing_count": preparing_count,
        "failed_count": failed_count,
        "partial_count": partial_count,
        "today": today,
        "next_date": next_date,
        "first_date": dates[0] if dates else None,
        "last_date": dates[-1] if dates else None,
        "row_states": _row_states(rows, start_time, end_time, now),
    }


def status_payload(sid: str, row_index: int) -> dict:
    state = reconcile(sid, row_index)
    status = status_of(state)
    interrupted = bool(state and state.get("interrupted"))
    active = status is GenerationStatus.RUNNING or (
        status is GenerationStatus.PAUSED and not interrupted)
    guide = guide_status(sid, row_index)
    has_content = guide is GuideStatus.COMPLETE or bool(storage.load_sections(sid, row_index))
    return {
        "status": (state or {}).get("status"),
        "active": active,
        "completed_requests": (state or {}).get("completed_requests", 0),
        "total_requests": (state or {}).get("total_requests", 0),
        # Changes whenever the rendered page would change, so the client only refetches then.
        "version": revision(state),
        "guide_status": guide.value,
        "error": (state or {}).get("error") if status is GenerationStatus.ERROR else None,
        "interrupted": interrupted,
        "actions": allowed_actions(state, has_content),
    }
