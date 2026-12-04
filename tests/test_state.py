"""Explicit state machine contracts: transition table, legacy migration, derived
guide status, and the routes that expose each state."""

import time

import pytest
from fastapi.testclient import TestClient

from app import llm, storage
from app import state as sm
from tests.test_prepare import (
    ROWS,
    _create_session,
    _make_client,
    _prepare_mocks,
    _wait_preparation_done,
)

def _wait_run_released(sid: str, row_index: int, timeout: float = 2.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not sm.run_active(sid, row_index):
            return
        time.sleep(0.01)
    raise AssertionError("run registry still holds a finished worker")


GENERATION = {
    "short_briefing": "Briefing.",
    "sections": [{"title": "Key ideas", "content": "Self-attention."}],
}


def test_transition_table_accepts_legal_pairs():
    cases = [
        (None, sm.GenerationEvent.START, sm.GenerationStatus.RUNNING),
        ({"status": "complete"}, sm.GenerationEvent.START, sm.GenerationStatus.RUNNING),
        ({"status": "error"}, sm.GenerationEvent.START, sm.GenerationStatus.RUNNING),
        ({"status": "running"}, sm.GenerationEvent.PAUSE, sm.GenerationStatus.PAUSED),
        ({"status": "paused"}, sm.GenerationEvent.RESUME, sm.GenerationStatus.RUNNING),
        ({"status": "running"}, sm.GenerationEvent.COMPLETE, sm.GenerationStatus.COMPLETE),
        ({"status": "running"}, sm.GenerationEvent.FAIL, sm.GenerationStatus.ERROR),
        ({"status": "paused"}, sm.GenerationEvent.FAIL, sm.GenerationStatus.ERROR),
        ({"status": "running"}, sm.GenerationEvent.INTERRUPT, sm.GenerationStatus.PAUSED),
        (None, sm.GenerationEvent.CLEAR, None),
        ({"status": "complete"}, sm.GenerationEvent.CLEAR, None),
        ({"status": "error"}, sm.GenerationEvent.CLEAR, None),
    ]
    for state, event, expected in cases:
        assert sm.transition(state, event) is expected, (state, event)


@pytest.mark.parametrize("state, event", [
    ({"status": "running"}, sm.GenerationEvent.START),
    ({"status": "paused"}, sm.GenerationEvent.START),
    ({"status": "complete"}, sm.GenerationEvent.PAUSE),
    ({"status": "running"}, sm.GenerationEvent.RESUME),
    ({"status": "running"}, sm.GenerationEvent.CLEAR),
    ({"status": "paused"}, sm.GenerationEvent.COMPLETE),
])
def test_transition_table_rejects_illegal_pairs(state, event):
    with pytest.raises(sm.InvalidTransition):
        sm.transition(state, event)


def test_running_start_message_is_user_facing():
    with pytest.raises(sm.InvalidTransition) as excinfo:
        sm.transition({"status": "running"}, sm.GenerationEvent.START)
    assert str(excinfo.value) == "This guide is already generating. Wait for it to finish."


def test_interrupted_paused_can_restart_and_clear():
    interrupted = {"status": "paused", "interrupted": True}
    assert sm.transition(interrupted, sm.GenerationEvent.START) is sm.GenerationStatus.RUNNING
    assert sm.transition(interrupted, sm.GenerationEvent.CLEAR) is None
    with pytest.raises(sm.InvalidTransition):
        sm.transition({"status": "paused", "interrupted": False}, sm.GenerationEvent.START)


def test_completed_requests_and_legacy_section_migration():
    assert sm.completed_requests([True, True, False, False], 2) == 3
    assert sm.completed_requests([True, True, True, True], 2) == 4

    legacy = {"completed_sections": 2}
    assert sm.normalize_section_done(legacy, 4) == [True, True, False, False]
    assert "completed_sections" not in legacy
    assert sm.normalize_section_done(legacy, 4) == [True, True, False, False]

    longer = {"section_done": [True, False, True, True, True]}
    assert sm.normalize_section_done(longer, 3) == [True, False, True]


def test_guide_status_precedence(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    sid = storage.create_session("raw", "V", "14:15", "15:45", "s.txt")
    storage.save_parsed(sid, ROWS)
    storage.save_selection(sid, ROWS)

    assert sm.guide_status(sid, 0) is sm.GuideStatus.MISSING

    storage.save_generation_state(sid, 0, {"status": "running"})
    assert sm.guide_status(sid, 0) is sm.GuideStatus.RUNNING

    storage.save_generation_state(sid, 0, {"status": "error", "error": "boom"})
    assert sm.guide_status(sid, 0) is sm.GuideStatus.FAILED

    storage.clear_generation_state(sid, 0)
    storage.save_section(sid, 0, 0, {"title": "Only one", "content": "Content."})
    assert sm.guide_status(sid, 0) is sm.GuideStatus.PARTIAL

    storage.save_preparation(sid, 0, {"sections": [{"title": "Only one", "content": "x"}]})
    assert sm.guide_status(sid, 0) is sm.GuideStatus.COMPLETE


def test_stale_running_run_is_reconciled_to_interrupted(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    sid = storage.create_session("raw", "V", "14:15", "15:45", "s.txt")
    storage.save_parsed(sid, ROWS)
    storage.save_selection(sid, ROWS)
    storage.save_generation_state(sid, 0, {"status": "running", "run_id": "abc"})

    view = sm.prepare_view(sid, 0)
    assert view["guide_status"] == "interrupted"
    assert view["is_interrupted"] is True
    assert view["actions"]["resume"] is True
    assert view["actions"]["regenerate"] is False

    persisted = storage.load_generation_state(sid, 0)
    assert persisted["status"] == "paused"
    assert persisted["interrupted"] is True


def test_seeded_running_state_without_run_id_is_not_reconciled(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    sid = storage.create_session("raw", "V", "14:15", "15:45", "s.txt")
    storage.save_parsed(sid, ROWS)
    storage.save_selection(sid, ROWS)
    storage.save_generation_state(sid, 0, {"status": "running"})

    assert sm.prepare_view(sid, 0)["guide_status"] == "fetching"
    assert storage.load_generation_state(sid, 0)["status"] == "running"


def test_pause_and_resume_reasons_are_rendered(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)

    paused = client.post(f"/prepare/{sid}/0/pause", follow_redirects=False)
    assert paused.status_code == 409
    assert "not currently generating" in paused.text

    storage.save_generation_state(sid, 0, {
        "status": "paused", "arxiv_query": "", "section_titles": [],
        "section_done": [], "completed_requests": 0, "total_requests": 0})
    _prepare_mocks(monkeypatch, generation=GENERATION)

    resumed = client.post(f"/prepare/{sid}/0/resume", follow_redirects=False)
    assert resumed.status_code == 303
    assert _wait_preparation_done(tmp_path, sid, 0)

    again = client.post(f"/prepare/{sid}/0/resume", follow_redirects=False)
    assert again.status_code == 409
    assert "not paused" in again.text


def test_regenerate_after_error_starts_new_run(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)

    storage.save_generation_state(sid, 0, {
        "status": "error", "error": "boom", "run_id": "old",
        "arxiv_query": "", "section_titles": [], "section_done": [],
        "completed_requests": 0, "total_requests": 0})
    _prepare_mocks(monkeypatch, generation=GENERATION)

    r = client.post(f"/prepare/{sid}/0/regenerate", data={"arxiv_query": ""},
                    follow_redirects=False)
    assert r.status_code == 303
    assert _wait_preparation_done(tmp_path, sid, 0)
    _wait_run_released(sid, 0)


def test_generate_while_running_returns_conflict_and_keeps_state(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)

    seeded = {"status": "running", "completed_requests": 1, "total_requests": 4,
              "section_done": [False, False], "section_titles": ["A"]}
    storage.save_generation_state(sid, 0, dict(seeded))

    r = client.post(f"/prepare/{sid}/0/generate", data={"arxiv_query": ""},
                    follow_redirects=False)
    assert r.status_code == 409
    assert "already generating" in r.text
    assert storage.load_generation_state(sid, 0) == seeded

    r = client.post(f"/prepare/{sid}/0/regenerate", data={"arxiv_query": ""},
                    follow_redirects=False)
    assert r.status_code == 409
    assert storage.load_generation_state(sid, 0) == seeded


def test_status_payload_exposes_actions_and_guide_state(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)

    storage.save_generation_state(sid, 0, {"status": "running"})
    body = client.get(f"/prepare/{sid}/0/status").json()
    assert body["status"] == "running"
    assert body["active"] is True
    assert body["guide_status"] == "fetching"
    assert body["actions"]["pause"] is True
    assert body["actions"]["clear"] is False

    storage.save_generation_state(sid, 0, {"status": "complete"})
    storage.save_preparation(sid, 0, {"sections": []})
    done = client.get(f"/prepare/{sid}/0/status").json()
    assert done["active"] is False
    assert done["actions"]["regenerate"] is True
    assert done["actions"]["generate"] is False

    version = done["version"]
    storage.save_generation_state(sid, 0, {"status": "error", "error": "boom"})
    assert client.get(f"/prepare/{sid}/0/status").json()["version"] != version


def test_session_view_counts_partial_and_failed(tmp_path, monkeypatch):
    rows = [{"date": "2026-10-27", "student": "Alice", "paper": "P1"},
            {"date": "2026-10-27", "student": "Bob", "paper": "P2"}]
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(
        llm, "parse_schedule",
        lambda text, assume_year=None: {"course_title": "", "sessions": rows})
    from app.main import app
    client = TestClient(app)
    r = client.post("/parse", data={"pasted_text": "schedule", "venue": "Sand 14",
                                    "assume_year": "2026", "start_time": "14:15",
                                    "end_time": "15:45"}, follow_redirects=False)
    sid = r.headers["location"].split("/")[-1]
    r = client.post(f"/generate/{sid}", data={"row_index": ["0", "1"], "venue": "Sand 14",
                                              "start_time": "14:15", "end_time": "15:45",
                                              "course_title": ""}, follow_redirects=False)
    assert r.status_code == 303

    storage.save_generation_state(sid, 0, {"status": "running"})
    storage.save_generation_state(sid, 1, {"status": "error", "error": "boom"})

    view = sm.session_view(sid)
    assert view["preparing_count"] == 1
    assert view["failed_count"] == 1
    assert view["prepare_statuses"] == ["fetching", "failed"]

    page = client.get(f"/session/{sid}").text
    assert 'data-guide-state="failed"' in page


def test_delete_session_forgets_run_registry(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)

    run_id = sm.claim_run(sid, 0)
    assert run_id is not None
    assert sm.run_active(sid, 0) is True

    r = client.post(f"/delete/{sid}", follow_redirects=False)
    assert r.status_code == 303
    assert sm.run_active(sid, 0) is False


def test_previous_worker_cannot_release_a_resumed_run(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    sid = storage.create_session("raw", "V", "14:15", "15:45", "s.txt")
    storage.save_parsed(sid, ROWS)
    storage.save_selection(sid, ROWS)
    storage.save_generation_state(sid, 0, {"status": "paused"})

    first = sm.claim_run(sid, 0)
    assert sm.claim_run(sid, 0) is None
    sm.finish_run(sid, 0, first)
    second = sm.claim_run(sid, 0)
    assert second is not None and second != first

    # The thread that owned ``first`` finishing late must not unregister ``second``.
    sm.finish_run(sid, 0, first)
    assert sm.run_active(sid, 0) is True
    assert storage.load_generation_state(sid, 0)["run_id"] == second


def test_partial_guide_renders_with_incomplete_banner(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)

    # A terminal state with no final record: the sections that did land are shown.
    storage.save_generation_state(sid, 0, {
        "status": "complete", "run_id": "",
        "section_titles": ["Alpha", "Beta"], "section_done": [True, False, False, False],
        "completed_requests": 2, "total_requests": 4})
    storage.save_section(sid, 0, 0, {"title": "Alpha", "content": "Alpha content."})

    page = client.get(f"/prepare/{sid}/0").text
    assert 'data-guide-state="partial"' in page
    assert "This guide is incomplete: 1 of 4 sections were saved." in page
    assert "Alpha content." in page

    assert 'data-guide-state="partial"' in client.get(f"/session/{sid}").text
    assert "1 partial" in client.get("/history").text


def test_interrupted_guide_resumes_to_complete(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)
    storage.save_generation_state(sid, 0, {"status": "running", "run_id": "gone"})
    assert sm.prepare_view(sid, 0)["is_interrupted"] is True
    banner = client.get(f"/prepare/{sid}/0").text
    assert "Generation was interrupted when the server restarted. Resume to continue" in banner
    assert "Resume AI requests" in banner

    _prepare_mocks(monkeypatch, generation=GENERATION)
    r = client.post(f"/prepare/{sid}/0/resume", follow_redirects=False)
    assert r.status_code == 303
    assert _wait_preparation_done(tmp_path, sid, 0)
    state = storage.load_generation_state(sid, 0)
    assert state["status"] == "complete"
    assert state["interrupted"] is False


def test_session_row_timing_matches_history_for_ended_talk(tmp_path, monkeypatch):
    from datetime import date

    rows = [{"date": date.today().isoformat(), "student": "Alice", "paper": "P1"}]
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(
        llm, "parse_schedule",
        lambda text, assume_year=None: {"course_title": "", "sessions": rows})
    from app.main import app
    client = TestClient(app)
    r = client.post("/parse", data={"pasted_text": "schedule", "venue": "Sand 14",
                                    "assume_year": "2026", "start_time": "00:00",
                                    "end_time": "00:01"}, follow_redirects=False)
    sid = r.headers["location"].split("/")[-1]
    client.post(f"/generate/{sid}", data={"row_index": "0", "venue": "Sand 14",
                                          "start_time": "00:00", "end_time": "00:01",
                                          "course_title": ""}, follow_redirects=False)

    assert sm.session_view(sid)["row_states"] == ["past"]
    assert ">past<" in client.get(f"/session/{sid}").text
    assert sm.session_summaries()[0]["next_at"] is None


def test_request_counting_has_no_claim_map_by_default():
    # titles + AI sections + closing; the claim map is only built on request
    assert sm.total_requests(3) == 5
    assert sm.completed_requests([True, False, False, False, False], 3) == 2
    assert sm.completed_requests([True, True, True, True, True], 3) == 5
    assert "claims_done" not in sm.new_preparation_state("q")


def test_orphaned_run_reads_as_interrupted_on_list_views(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)
    # Persisted ``running`` from a worker that died with the server; nobody has
    # opened the guide yet, so reconcile has not rewritten it.
    storage.save_generation_state(sid, 0, {"status": "running", "run_id": "gone"})
    assert sm.guide_status(sid, 0) is sm.GuideStatus.INTERRUPTED
    assert storage.load_generation_state(sid, 0)["status"] == "running"  # read-only
    assert 'data-guide-state="interrupted"' in client.get(f"/session/{sid}").text
