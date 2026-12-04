"""On-request parts (app/parts.py): what is missing, generating one part at a time,
rebuilt inputs, migration of old guides, refusals and provenance."""

import threading
import time

from app import arxiv, llm, main, parts, storage
from tests.test_prepare import (MOCK_CLAIMS, MOCK_PAPER, _create_session, _generated_guide,
                          _make_client, _paper_with_text, _prepare_mocks, _question,
                          _wait_critical)

sm = main.sm
QUESTIONS, TAKEAWAY = llm.FIXED_SECTION_TITLES
PAPER_TEXT = _paper_with_text()["paper_text"]


def _seed(sid, titles, written=(), closing=False, status="paused", interrupted=False,
          paper_text=True, legacy=False, record=False, source=None):
    """A guide as the pipeline leaves it: some sections written, maybe the closing."""
    done = [i in written for i in range(len(titles))] + [closing, closing]
    sections = {i: {"title": titles[i], "content": f"{titles[i]} body."} for i in written}
    if closing:
        if legacy:
            sections[len(titles)] = {"title": QUESTIONS, "content": "rendered",
                                     "questions": [_question("Old critical question?")]}
        else:
            sections[len(titles)] = {"title": QUESTIONS, "content": "- Plain one?"}
        sections[len(titles) + 1] = {"title": TAKEAWAY, "content": "The take-away."}
    for index, section in sections.items():
        storage.save_section(sid, 0, index, section)
    storage.save_generation_state(sid, 0, {
        "status": status, "interrupted": interrupted, "run_id": "",
        "arxiv_query": MOCK_PAPER["title"],
        "source": dict(MOCK_PAPER) if source is None else source,
        "section_titles": list(titles), "section_done": done,
        "short_briefing": "Briefing." if closing else "", "prerequisites": "",
        "completed_requests": sm.completed_requests(done, len(titles)),
        "total_requests": sm.total_requests(len(titles)),
        "quote_verification": {"match_rate": 1.0} if legacy else {},
    })
    if paper_text:
        storage.save_paper_text(sid, 0, PAPER_TEXT)
        storage.save_source_file(sid, 0, "text.txt", PAPER_TEXT)
    if record:
        storage.save_preparation(sid, 0, {
            "generated_at": "2026-01-01T00:00:00+00:00",
            "source": dict(MOCK_PAPER) if source is None else source,
            "short_briefing": "Briefing." if closing else "", "prerequisites": "",
            "sections": [sections[i] for i in sorted(sections)],
            "quote_verification": {"match_rate": 1.0} if legacy else {},
        })


def _wait_idle(sid, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not sm.parts_active(sid, 0):
            return
        time.sleep(0.01)
    raise AssertionError(f"parts still running: {sm.running_parts(sid, 0)!r}")


def _post_part(client, sid, key):
    return client.post(f"/prepare/{sid}/0/parts/{key}", follow_redirects=False)


def _missing(sid):
    return [part.key for part in parts.missing_parts(parts.Snapshot.load(sid, 0))]


def _part_forms(page, sid):
    return page.count(f'action="/prepare/{sid}/0/parts/')


# --- what is missing ------------------------------------------------------------

def test_missing_parts_follow_the_saved_files(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)
    assert _missing(sid) == []  # nothing to build on: Generate covers it

    _seed(sid, ["A", "B"], written={0})
    assert _missing(sid) == ["section-1", "closing", "critical"]
    assert parts.find(parts.Snapshot.load(sid, 0), "critical").requests == 2

    storage.save_claims(sid, 0, {"claims": MOCK_CLAIMS})
    assert parts.find(parts.Snapshot.load(sid, 0), "critical").requests == 1


def test_old_guide_misses_plain_questions_but_not_critical(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)
    _seed(sid, ["A"], written={0}, closing=True, status="complete", legacy=True, record=True)
    assert _missing(sid) == ["plain-questions"]


def test_finished_new_guide_misses_only_critical(tmp_path, monkeypatch):
    client, sid, calls = _generated_guide(tmp_path, monkeypatch)
    assert _missing(sid) == ["critical"]
    page = client.get(f"/prepare/{sid}/0").text
    assert _part_forms(page, sid) == 1
    assert "2 AI requests" in page


# --- generating parts -----------------------------------------------------------

def test_paused_guide_is_finished_piece_by_piece(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)
    calls = _prepare_mocks(monkeypatch, generation={"short_briefing": "Brief."})
    _seed(sid, ["Alpha", "Beta"])

    page = client.get(f"/prepare/{sid}/0").text
    # One button per missing part: two sections, the closing and the critical questions.
    assert _part_forms(page, sid) == 4
    assert 'id="pending-1"' in page and 'action="/prepare/%s/0/parts/section-1"' % sid in page

    for key in ("section-0", "section-1", "closing"):
        r = _post_part(client, sid, key)
        assert r.status_code == 303
    _wait_idle(sid)

    state = storage.load_generation_state(sid, 0)
    assert state["status"] == "complete"
    assert state["section_done"] == [True, True, True, True]
    assert state["completed_requests"] == state["total_requests"] == 4
    record = storage.load_preparation(sid, 0)
    assert [s["title"] for s in record["sections"]] == ["Alpha", "Beta", QUESTIONS, TAKEAWAY]
    assert record["short_briefing"] == "Brief."
    # Exactly the missing requests, and no titles request or re-fetch.
    assert calls["generate"] == 0 and calls["extract"] == [] and len(calls["closing"]) == 1
    # Provenance: every generated output says which part made it.
    assert [s["made_by"]["part"] for s in record["sections"]] == [
        "section-0", "section-1", "closing", "closing"]
    assert {s["made_by"]["prompt"] for s in record["sections"][2:]} == {
        llm.prompt_fingerprint(llm.PREPARATION_CLOSING_SYSTEM_PROMPT)}

    assert _missing(sid) == ["critical"]
    assert "Guide ready" in client.get(f"/prepare/{sid}/0").text


def test_parts_rebuild_a_missing_paper_text_once(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)
    calls = _prepare_mocks(monkeypatch)
    base_extract = arxiv.extract_paper

    def slow_extract(paper):
        time.sleep(0.1)  # keep both parts inside the re-fetch at once
        return base_extract(paper)

    monkeypatch.setattr(arxiv, "extract_paper", slow_extract)
    _seed(sid, ["Alpha", "Beta"], paper_text=False)
    page = client.get(f"/prepare/{sid}/0").text
    assert "re-fetches the paper first" in page

    assert _post_part(client, sid, "section-0").status_code == 303
    assert _post_part(client, sid, "section-1").status_code == 303
    _wait_idle(sid)

    # Single-flight: one re-fetch for both parts, from the saved arXiv id.
    assert len(calls["extract"]) == 1
    assert calls["extract"][0]["arxiv_id"] == MOCK_PAPER["arxiv_id"]
    assert storage.load_paper_text(sid, 0) == PAPER_TEXT
    assert storage.load_source_file(sid, 0, "text.txt") == PAPER_TEXT
    assert calls["generate"] == 0
    assert _missing(sid) == ["closing", "critical"]


def test_critical_questions_on_an_old_guide_without_paper_text(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)
    calls = _prepare_mocks(monkeypatch)
    _seed(sid, ["A"], written={0}, closing=True, status="complete", paper_text=False,
          record=True)

    assert _post_part(client, sid, "critical").status_code == 303
    record = _wait_critical(sid, 0, "complete")
    assert len(calls["extract"]) == 1 and calls["claims"] == 1 and len(calls["critical"]) == 1
    assert calls["generate"] == 0 and calls["closing"] == []
    assert record["made_by"]["part"] == "critical"
    assert storage.load_preparation(sid, 0)["sections"][0]["content"] == "A body."


def test_plain_questions_move_old_questions_to_critical(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)
    calls = _prepare_mocks(monkeypatch)
    _seed(sid, ["A"], written={0}, closing=True, status="complete", legacy=True, record=True)
    storage.save_claims(sid, 0, {"claims": MOCK_CLAIMS})

    page = client.get(f"/prepare/{sid}/0").text
    assert "its earlier questions are under" in page and "Old critical question?" in page

    assert _post_part(client, sid, "plain-questions").status_code == 303
    _wait_idle(sid)

    assert len(calls["plain"]) == 1
    assert calls["closing"] == [] and calls["critical"] == [] and calls["claims"] == 0
    critical = storage.load_critical(sid, 0)
    assert critical["status"] == "complete"
    assert [q["question"] for q in critical["items"]] == ["Old critical question?"]
    assert critical["verification"] == {"match_rate": 1.0}
    assert critical["made_by"]["migrated_from"] == "questions-section"

    section = storage.load_sections(sid, 0)[1]
    assert section["content"] == "- A plain question?" and "questions" not in section
    assert section["made_by"]["part"] == "plain-questions"
    record = storage.load_preparation(sid, 0)
    assert record["sections"][1] == section

    page = client.get(f"/prepare/{sid}/0").text
    assert "<li>A plain question?</li>" in page and "Old critical question?" in page
    assert "its earlier questions are under" not in page
    assert _part_forms(page, sid) == 0
    assert _missing(sid) == []


def test_failed_part_keeps_saved_work_and_can_be_retried(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)
    calls = _prepare_mocks(monkeypatch)
    _seed(sid, ["A"], written={0}, closing=True, status="complete", record=True)

    def failing(_paper, claims, discussion=None):
        raise ValueError("LLM response is missing critical questions.")

    base_critical = llm.generate_critical_questions
    monkeypatch.setattr(llm, "generate_critical_questions", failing)
    _post_part(client, sid, "critical")
    _wait_critical(sid, 0, "error")
    # The claim map was saved before the failure, so the retry reuses it.
    assert calls["claims"] == 1 and storage.load_claims(sid, 0) is not None
    page = client.get(f"/prepare/{sid}/0").text
    assert "LLM response is missing critical questions." in page and ">Try again</button>" in page

    monkeypatch.setattr(llm, "generate_critical_questions", base_critical)
    assert _post_part(client, sid, "critical").status_code == 303
    _wait_critical(sid, 0, "complete")
    assert calls["claims"] == 1 and len(calls["critical"]) == 1


# --- refusals and recovery ------------------------------------------------------

def test_parts_wait_for_an_in_flight_generation(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)
    _prepare_mocks(monkeypatch, generation={
        "short_briefing": "B", "sections": [{"title": "Alpha", "content": "A."},
                                            {"title": "Beta", "content": "B."}]})
    started, release = threading.Event(), threading.Event()
    content_calls = []

    def gated(paper, title, other_titles=None):
        content_calls.append(title)
        if title == "Beta":
            started.set()
            assert release.wait(timeout=5)
        return f"{title} body."

    monkeypatch.setattr(llm, "generate_preparation_section_content", gated)
    client.post(f"/prepare/{sid}/0/generate", data={"arxiv_query": ""}, follow_redirects=False)
    assert started.wait(timeout=5)
    assert client.post(f"/prepare/{sid}/0/pause", follow_redirects=False).status_code == 303

    # Beta is still being written by the paused worker: a button must not request it again.
    r = _post_part(client, sid, "section-1")
    assert r.status_code == 409 and "Wait for the current generation to stop first." in r.text
    assert "Available once the current generation stops." in client.get(f"/prepare/{sid}/0").text

    release.set()
    deadline = time.time() + 3
    while sm.run_active(sid, 0) and time.time() < deadline:
        time.sleep(0.01)
    assert content_calls.count("Beta") == 1
    assert "section-1" not in _missing(sid)


def test_resume_regenerate_and_clear_wait_for_running_parts(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)
    _prepare_mocks(monkeypatch)
    _seed(sid, ["Alpha", "Beta"], interrupted=True)
    started, release = threading.Event(), threading.Event()

    def gated(paper, title, other_titles=None):
        started.set()
        assert release.wait(timeout=5)
        return f"{title} body."

    monkeypatch.setattr(llm, "generate_preparation_section_content", gated)
    assert _post_part(client, sid, "section-0").status_code == 303
    assert started.wait(timeout=5)

    busy = "Wait for the parts being generated to finish."
    for path, data in (("resume", None), ("regenerate", {"arxiv_query": ""}), ("clear", None)):
        r = client.post(f"/prepare/{sid}/0/{path}", data=data, follow_redirects=False)
        assert r.status_code == 409 and busy in r.text, path
    r = _post_part(client, sid, "section-0")
    assert r.status_code == 409 and "already being generated" in r.text

    status = client.get(f"/prepare/{sid}/0/status").json()
    assert status["parts"] == {"section-0": "running"} and status["parts_running"] is True
    assert "section-0=running" in status["version"]

    release.set()
    _wait_idle(sid)
    assert client.get(f"/prepare/{sid}/0/status").json()["parts"] == {}
    assert storage.load_generation_state(sid, 0)["status"] == "paused"
    assert client.post(f"/prepare/{sid}/0/clear", follow_redirects=False).status_code == 303


def test_stale_running_part_becomes_a_retryable_error(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)
    _prepare_mocks(monkeypatch)
    _seed(sid, ["Alpha"])
    # Left "running" by a server restart: no live job.
    storage.save_job(sid, 0, "section-0", {"status": "running"})

    assert client.get(f"/prepare/{sid}/0/status").json()["parts"]["section-0"] == "error"
    page = client.get(f"/prepare/{sid}/0").text
    assert "Generating this was interrupted. Try again." in page
    assert 'id="part-btn-section-0">Try again</button>' in page
    assert _post_part(client, sid, "section-0").status_code == 303
    _wait_idle(sid)
    assert "section-0" not in storage.load_jobs(sid, 0)


def test_main_run_records_provenance(tmp_path, monkeypatch):
    client, sid, calls = _generated_guide(tmp_path, monkeypatch)
    sections = storage.load_preparation(sid, 0)["sections"]
    assert [s["made_by"]["part"] for s in sections] == ["section-0", "closing", "closing"]
    assert sections[0]["made_by"]["prompt"] == llm.prompt_fingerprint(
        llm.PREPARATION_SECTION_SYSTEM_PROMPT)


# --- dry-run report ---------------------------------------------------------------

def test_report_lists_missing_parts_without_calling_anything(tmp_path, monkeypatch):
    client = _make_client(tmp_path, monkeypatch)
    sid = _create_session(client)
    calls = _prepare_mocks(monkeypatch)
    _seed(sid, ["Alpha", "Beta"], written={0}, paper_text=False)
    storage.save_claims(sid, 0, {"claims": MOCK_CLAIMS})

    rows = parts.report()
    assert rows == [{
        "sid": sid, "row_index": 0, "status": "paused", "title": MOCK_PAPER["title"],
        "parts": [{"key": "section-1", "requests": 1}, {"key": "closing", "requests": 1},
                  {"key": "critical", "requests": 1}],
        "refetch_paper": True, "buildable": True,
    }]
    text = parts.format_report(rows)
    assert "section-1(1), closing(1), critical(1)  [re-fetches paper]" in text
    assert "3 AI requests to generate everything missing." in text
    assert calls["extract"] == [] and calls["closing"] == []
