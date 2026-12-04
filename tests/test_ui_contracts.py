"""Presentation-layer contracts the design review asked for: distinct titles,
user-facing status copy, per-paper link names, a gapless heading outline, and
in-app delete confirmation instead of native confirm()."""

from fastapi.testclient import TestClient

from app import storage
from app import llm as llm_mod


def make_client(tmp_path, monkeypatch, rows, course_title=""):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(
        llm_mod, "parse_schedule",
        lambda text, assume_year=None: {"course_title": course_title, "sessions": rows})
    from app.main import app
    return TestClient(app)


def _parse(client):
    r = client.post("/parse", data={"pasted_text": "schedule text", "venue": "Sand 14",
                                    "assume_year": "2026", "start_time": "14:15", "end_time": "15:45"},
                    follow_redirects=False)
    return r.headers["location"].split("/")[-1]


def test_document_titles_differ_per_page(tmp_path, monkeypatch):
    rows = [{"date": "2026-10-27", "student": "Alice", "paper": "Attention Is All You Need"}]
    client = make_client(tmp_path, monkeypatch, rows)
    sid = _parse(client)

    assert "<title>Confirm 1 session · Seminar Assistant</title>" in client.get(f"/confirm/{sid}").text
    assert "<title>History · Seminar Assistant</title>" in client.get("/history").text
    assert "<title>Settings · Seminar Assistant</title>" in client.get("/settings").text
    assert "<title>New schedule · Seminar Assistant</title>" in client.get("/").text


def test_status_badge_uses_user_language(tmp_path, monkeypatch):
    rows = [{"date": "2026-10-27", "student": "Alice", "paper": "P1"},
            {"date": "2026-11-03", "student": "Bob", "paper": "P2"}]
    client = make_client(tmp_path, monkeypatch, rows)
    sid = _parse(client)

    page = client.get("/history").text
    assert ">Not scheduled yet<" in page
    assert ">parsed<" not in page

    client.post(f"/generate/{sid}", data={"row_index": ["0", "1"], "venue": "Sand 14",
                                          "start_time": "14:15", "end_time": "15:45",
                                          "course_title": ""},
                follow_redirects=False)
    assert ">Calendar created<" in client.get("/history").text


def test_prepare_links_name_their_paper(tmp_path, monkeypatch):
    rows = [{"date": "2026-10-27", "student": "Alice", "paper": "Attention Is All You Need"}]
    client = make_client(tmp_path, monkeypatch, rows)
    sid = _parse(client)
    client.post(f"/generate/{sid}", data={"row_index": "0", "venue": "Sand 14",
                                          "start_time": "14:15", "end_time": "15:45",
                                          "course_title": ""},
                follow_redirects=False)

    page = client.get(f"/session/{sid}").text
    # The visible label starts the accessible name (WCAG 2.5.3); the title is visually hidden.
    assert 'Prepare<span class="visually-hidden"> guide for Attention Is All You Need</span></a>' in page


def test_heading_outline_has_no_gaps(tmp_path, monkeypatch):
    rows = [{"date": "2026-10-27", "student": "Alice", "paper": "Attention Is All You Need"},
            {"date": "2026-11-03", "student": "Bob", "paper": "BERT"}]
    client = make_client(tmp_path, monkeypatch, rows)
    sid = _parse(client)
    client.post(f"/generate/{sid}", data={"row_index": ["0", "1"], "venue": "Sand 14",
                                          "start_time": "14:15", "end_time": "15:45",
                                          "course_title": ""},
                follow_redirects=False)

    session = client.get(f"/session/{sid}").text
    assert '<h2 class="card-title section-label">Selected sessions</h2>' in session
    assert "<h3>" not in session.split('<h2 class="card-title section-label">', 1)[0]

    confirm = client.get(f"/confirm/{sid}").text
    assert '<h2 class="card-title">Sessions</h2>' in confirm
    assert ('<h2 class="card-title" id="event-details-title">Event details</h2>\n'
            '    <fieldset aria-labelledby="event-details-title">') in confirm
    assert "<legend" not in confirm
    assert "<legend" not in session


def test_delete_forms_use_in_app_dialog(tmp_path, monkeypatch):
    rows = [{"date": "2026-10-27", "student": "Alice", "paper": "P1"}]
    client = make_client(tmp_path, monkeypatch, rows)
    _parse(client)

    page = client.get("/history").text
    assert 'data-confirm-title="Delete this seminar session?"' in page
    assert 'data-confirm-accept="Delete seminar"' in page
    assert "onsubmit=" not in page
