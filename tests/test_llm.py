import json
import logging
from types import SimpleNamespace

import httpx
import openai
import pytest

from app import llm as llm_mod

logging.basicConfig(level=logging.INFO)


def test_parse_schedule_builds_messages_and_parses_json(monkeypatch):
    captured = {}

    class FakeResp:
        choices = [type("C", (), {"message": type("M", (), {
            "content": json.dumps({"course_title": "Seminar: Advanced Machine Learning",
                                   "sessions": [
                {"date": "2026-10-27", "student": "Alice", "paper": "Attention Is All You Need",
                 "paper_url": "https://arxiv.org/abs/1706.03762"}
            ]})})()})()]

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return FakeResp()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    monkeypatch.setattr(llm_mod, "_client", lambda: FakeClient())
    result = llm_mod.parse_schedule("27.10. Alice - Attention Is All You Need", assume_year=2026)
    assert result == {"course_title": "Seminar: Advanced Machine Learning",
                      "sessions": [{"date": "2026-10-27", "student": "Alice",
                                    "paper": "Attention Is All You Need",
                                    "paper_url": "https://arxiv.org/abs/1706.03762"}]}
    assert "sessions" in captured["messages"][1]["content"] or captured["response_format"] == {"type": "json_object"}
    assert "course_title" in captured["messages"][0]["content"]
    assert captured["model"] == llm_mod.get_settings().llm_model


def test_parse_schedule_extracts_paper_url_from_hyperlinks(monkeypatch):
    class FakeResp:
        choices = [type("C", (), {"message": type("M", (), {
            "content": json.dumps({"course_title": None, "sessions": [
                {"date": "2026-10-27", "student": "Alice", "paper": "Attention Is All You Need",
                 "paper_url": "[Attention Is All You Need](https://arxiv.org/abs/1706.03762)"},
                {"date": "2026-10-27", "student": "Bob", "paper": "BERT",
                 "paper_url": '<a href="https://arxiv.org/abs/1706.03762">BERT</a>'},
            ]})})()})()]

    class FakeCompletions:
        def create(self, **kwargs):
            return FakeResp()

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(llm_mod, "_client", lambda: FakeClient())
    result = llm_mod.parse_schedule("schedule", assume_year=2026)
    assert [r["paper_url"] for r in result["sessions"]] == [
        "https://arxiv.org/abs/1706.03762",
        "https://arxiv.org/abs/1706.03762",
    ]


def test_parse_schedule_logs_request_and_response(monkeypatch, caplog):
    class FakeResp:
        choices = [type("C", (), {"message": type("M", (), {
            "content": json.dumps({"course_title": None, "sessions": [
                {"date": "2026-10-27", "student": "Alice", "paper": "Attention Is All You Need"}
            ]})})()})()]

    class FakeCompletions:
        def create(self, **kwargs):
            return FakeResp()

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(llm_mod, "_client", lambda: FakeClient())

    with caplog.at_level(logging.INFO, logger="seminar.llm"):
        result = llm_mod.parse_schedule("27.10. Alice - Attention Is All You Need", assume_year=2026)
    assert result["course_title"] is None
    assert len(result["sessions"]) == 1
    assert result["sessions"][0]["paper_url"] == ""

    messages = [r.message for r in caplog.records]
    assert any("LLM request" in m and "model=" in m for m in messages)
    assert any("LLM response" in m and "duration=" in m for m in messages)
    assert any("1 session" in m for m in messages)


def test_preparation_chat_reports_token_usage(monkeypatch):
    captured = []

    class FakeUsage:
        prompt_tokens = 10
        completion_tokens = 5
        total_tokens = 15

    class FakeMessage:
        content = json.dumps({"sections": [{"title": "Background"}]})

    class FakeChoice:
        message = FakeMessage()

    class FakeResp:
        choices = [FakeChoice()]
        usage = FakeUsage()

    class FakeCompletions:
        def create(self, **kwargs):
            return FakeResp()

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(llm_mod, "_client", lambda: FakeClient())
    llm_mod.set_usage_callback(captured.append)
    try:
        titles = llm_mod.generate_preparation_section_titles({
            "title": "Test paper",
            "authors": [],
            "published": "",
            "categories": [],
            "abstract": "",
            "paper_text": "Some paper text.",
        })
    finally:
        llm_mod.clear_usage_callback()

    assert titles == ["Background"]
    assert captured == [{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                         "cached_tokens": 0}]


def test_generate_preparation_section_titles_caps_at_five(monkeypatch):
    seven_titles = [f"Section {i}" for i in range(1, 8)]
    content = json.dumps({"sections": [{"title": title} for title in seven_titles]})

    class FakeResp:
        choices = [type("C", (), {"message": type("M", (), {"content": content})})()]

    class FakeCompletions:
        def create(self, **kwargs):
            return FakeResp()

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(llm_mod, "_client", lambda: FakeClient())
    titles = llm_mod.generate_preparation_section_titles({
        "title": "Test paper",
        "authors": [],
        "published": "",
        "categories": [],
        "abstract": "",
        "paper_text": "Some paper text.",
    })

    assert titles == seven_titles[:5]


def test_preparation_section_content_includes_other_titles(monkeypatch):
    captured = []

    class FakeResp:
        def __init__(self):
            self.choices = [type("C", (), {"message": type("M", (), {
                "content": json.dumps({"content": "Section content."})
            })})()]

    class FakeCompletions:
        def create(self, **kwargs):
            captured.append(kwargs)
            return FakeResp()

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(llm_mod, "_client", lambda: FakeClient())
    paper = {
        "title": "Test paper",
        "authors": [],
        "published": "",
        "categories": [],
        "abstract": "",
        "paper_text": "Some paper text.",
    }
    ai_other = ["Background", "Results", "Questions Worth Asking the Speaker", "Key Take-Away"]

    llm_mod.generate_preparation_section_content(paper, "Method", ai_other)

    assert len(captured) == 1
    ai_user = captured[0]["messages"][1]["content"]
    assert "The other sections of this guide are: " + ", ".join(ai_other) in ai_user
    assert "do not produce content that belongs in those sections" in ai_user


def test_preparation_closing_is_one_request_and_includes_other_titles(monkeypatch):
    captured = []

    class FakeResp:
        choices = [type("C", (), {"message": type("M", (), {"content": json.dumps({
            "questions": "- Why does it work?\n- Where would it fail?",
            "take_away": "The idea.",
            "short_briefing": "A briefing.",
            "prerequisites": "Some background.",
        })})})()]

    class FakeCompletions:
        def create(self, **kwargs):
            captured.append(kwargs)
            return FakeResp()

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(llm_mod, "_client", lambda: FakeClient())
    paper = {"title": "Test paper", "authors": [], "published": "", "categories": [],
             "abstract": "", "paper_text": "Some paper text."}

    closing = llm_mod.generate_preparation_closing(paper, ["Background", "Method"])

    assert closing == {"questions": "- Why does it work?\n- Where would it fail?",
                       "take_away": "The idea.",
                       "short_briefing": "A briefing.", "prerequisites": "Some background."}
    assert len(captured) == 1
    user = captured[0]["messages"][1]["content"]
    assert "The other sections of this guide are: Background, Method" in user
    # Plain questions by default: no claim map, no reviewer discussion in the request.
    assert "Claim–evidence map" not in user
    assert "Reviewer discussion" not in user
    assert "non-specialist could comfortably ask" in user


def test_preparation_closing_requires_every_text_field(monkeypatch):
    _recording_client(monkeypatch, {"questions": "- Why?", "take_away": "",
                                    "short_briefing": "A briefing."})
    with pytest.raises(ValueError, match="take_away"):
        llm_mod.generate_preparation_closing({"paper_text": "Some paper text."})

    _recording_client(monkeypatch, {"questions": "", "take_away": "T",
                                    "short_briefing": "A briefing."})
    with pytest.raises(ValueError, match="missing questions"):
        llm_mod.generate_preparation_closing({"paper_text": "Some paper text."})


def test_preparation_closing_accepts_a_list_of_question_strings(monkeypatch):
    _recording_client(monkeypatch, {"questions": ["Why?", " ", "How?"], "take_away": "T",
                                    "short_briefing": "B"})
    closing = llm_mod.generate_preparation_closing({"paper_text": "Some paper text."})
    assert closing["questions"] == "- Why?\n- How?"


def test_cached_tokens_are_reported_from_prompt_token_details(monkeypatch):
    captured = []

    class FakeUsage:
        prompt_tokens = 100
        completion_tokens = 5
        total_tokens = 105
        prompt_tokens_details = type("D", (), {"cached_tokens": 80})()

    class FakeResp:
        choices = [type("C", (), {"message": type("M", (), {
            "content": json.dumps({"sections": [{"title": "Background"}]})})})()]
        usage = FakeUsage()

    class FakeCompletions:
        def create(self, **kwargs):
            return FakeResp()

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(llm_mod, "_client", lambda: FakeClient())
    llm_mod.set_usage_callback(captured.append)
    try:
        llm_mod.generate_preparation_section_titles({"paper_text": "Some paper text."})
    finally:
        llm_mod.clear_usage_callback()
    assert captured[0]["cached_tokens"] == 80


def test_preparation_section_content_omits_other_titles_suffix_by_default(monkeypatch):
    captured = []

    class FakeResp:
        choices = [type("C", (), {"message": type("M", (), {
            "content": json.dumps({"content": "Section content."})
        })})()]

    class FakeCompletions:
        def create(self, **kwargs):
            captured.append(kwargs)
            return FakeResp()

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(llm_mod, "_client", lambda: FakeClient())
    llm_mod.generate_preparation_section_content({
        "title": "Test paper",
        "authors": [],
        "published": "",
        "categories": [],
        "abstract": "",
        "paper_text": "Some paper text.",
    }, "Method")

    assert "The other sections of this guide are:" not in captured[0]["messages"][1]["content"]


def test_describe_error_summarises_transport_and_status_failures():
    request = httpx.Request("GET", "https://api.example/v1/models")
    assert llm_mod.describe_error(openai.APITimeoutError(request=request)) == \
        "The API did not respond within 15 seconds."

    exc = openai.APIConnectionError(request=request)
    exc.__cause__ = OSError("Connection refused")
    assert llm_mod.describe_error(exc) == "Could not reach the API: Connection refused"

    not_found = openai.NotFoundError(
        "Error code: 404",
        response=httpx.Response(404, request=request),
        body={"error": {}})
    assert llm_mod.describe_error(not_found) == \
        "Endpoint not found; check the Base URL (HTTP 404)."

    assert llm_mod.describe_error(ValueError("boom")) == "ValueError: boom"


def test_answer_question_sends_context_prefix_and_reports_usage(monkeypatch):
    captured = []

    class FakeUsage:
        prompt_tokens = 900
        completion_tokens = 20
        total_tokens = 920
        prompt_tokens_details = type("D", (), {"cached_tokens": 640})()

    class FakeResp:
        choices = [type("C", (), {"message": type("M", (), {"content": "**Answer**"})()})]
        usage = FakeUsage()

    class FakeCompletions:
        def create(self, **kwargs):
            captured.append(kwargs)
            return FakeResp()

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(llm_mod, "_client", lambda: FakeClient())
    reported = []
    history = [{"role": "user", "content": "Earlier question?"},
               {"role": "assistant", "content": "Earlier answer."},
               {"role": "user", "content": "Why attention?"}]
    llm_mod.set_usage_callback(reported.append)
    try:
        answer = llm_mod.answer_question("CONTEXT-MARKER paper text.", history)
    finally:
        llm_mod.clear_usage_callback()

    assert answer == "**Answer**"
    assert len(captured) == 1
    messages = captured[0]["messages"]
    assert messages[0]["role"] == "system"
    assert "Reference material" in messages[0]["content"]
    assert "CONTEXT-MARKER paper text." in messages[0]["content"]
    assert messages[1:] == history
    assert captured[0]["temperature"] == 0.2
    assert "response_format" not in captured[0]
    assert reported == [{"prompt_tokens": 900, "completion_tokens": 20,
                         "total_tokens": 920, "cached_tokens": 640}]


def test_answer_question_rejects_empty_content(monkeypatch):
    class FakeResp:
        choices = [type("C", (), {"message": type("M", (), {"content": "   "})()})]
        usage = None

    class FakeCompletions:
        def create(self, **kwargs):
            return FakeResp()

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(llm_mod, "_client", lambda: FakeClient())
    with pytest.raises(ValueError, match="LLM chat response was empty."):
        llm_mod.answer_question("context", [{"role": "user", "content": "hi"}])


def _recording_client(monkeypatch, payload):
    captured = []

    class FakeResp:
        choices = [type("C", (), {"message": type("M", (), {"content": json.dumps(payload)})})()]

    class FakeCompletions:
        def create(self, **kwargs):
            captured.append(kwargs)
            return FakeResp()

    class FakeClient:
        chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(llm_mod, "_client", lambda: FakeClient())
    return captured


PAPER = {"title": "Test paper", "authors": [], "published": "", "categories": [],
         "abstract": "", "paper_text": "Some paper text.", "source_kind": "latex",
         "versions": {"versions": [{"version": "v1", "date": "2023-09-28"},
                                   {"version": "v2", "date": "2024-04-12"}],
                      "comments": "ICLR 2024"}}


def test_claim_map_request_shares_the_prefix_and_normalizes(monkeypatch):
    captured = _recording_client(monkeypatch, {"claims": [
        {"id": "c1", "claim": "Main claim.", "artifact": "Table 1", "quote": "q",
         "location": "Intro", "assumptions": ["Unstated thing."]},
        {"claim": ""}]})

    claims = llm_mod.generate_claim_map(PAPER)

    assert claims == [{"id": "C1", "claim": "Main claim.", "artifact": "Table 1", "quote": "q",
                       "location": "Intro",
                       "assumptions": [{"text": "Unstated thing.", "stated": False}]}]
    messages = captured[0]["messages"]
    assert messages[0]["content"] == llm_mod.PREPARATION_COMMON_PROMPT
    user = messages[1]["content"]
    assert user.startswith(llm_mod._preparation_user_message(PAPER))
    assert "arXiv versions: v1 (2023-09-28), v2 (2024-04-12)" in user
    assert "converted from the authors' LaTeX source" in user


def test_claim_map_without_claims_raises(monkeypatch):
    _recording_client(monkeypatch, {"claims": []})
    with pytest.raises(ValueError, match="missing claims"):
        llm_mod.generate_claim_map(PAPER)


def test_critical_questions_append_claims_and_reviews_after_the_task(monkeypatch):
    raw = {"tag": "baseline", "claim_ids": ["C1"], "question": "Q?"}
    captured = _recording_client(monkeypatch, {"questions": [raw, "not a dict"]})
    discussion = {"available": True,
                  "reviews": [{"signature": "Reviewer_x", "text": "Weak baselines."}],
                  "author_responses": [{"signature": "Authors", "text": "Added one."}]}

    result = llm_mod.generate_critical_questions(PAPER, [{"id": "C1", "claim": "c"}],
                                                 discussion)

    assert result == [raw]
    messages = captured[0]["messages"]
    assert messages[0]["content"] == llm_mod.PREPARATION_COMMON_PROMPT
    user = messages[1]["content"]
    # The claim map and reviews follow the task, so the paper prefix stays shared.
    assert user.startswith(llm_mod._preparation_user_message(PAPER))
    assert (user.index("Task:") < user.index("Claim–evidence map")
            < user.index("Reviewer discussion from OpenReview (with author responses)"))
    assert "[Review by Reviewer_x]\nWeak baselines." in user
    assert "[Author response by Authors]\nAdded one." in user


def test_critical_questions_without_structured_questions_raise(monkeypatch):
    _recording_client(monkeypatch, {"questions": "- a markdown list"})
    with pytest.raises(ValueError, match="missing critical questions"):
        llm_mod.generate_critical_questions(PAPER, [{"id": "C1", "claim": "c"}])
