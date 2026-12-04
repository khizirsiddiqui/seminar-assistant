from types import SimpleNamespace

import httpx
import pytest

from app import arxiv


class _OkResponse:
    status_code = 200
    headers = {}


def test_get_with_retry_retries_transport_errors(monkeypatch):
    calls = {"n": 0}
    failures = 2

    class FlakyClient:
        def get(self, url, **kwargs):
            calls["n"] += 1
            if calls["n"] <= failures:
                raise httpx.ReadTimeout("timed out", request=httpx.Request("GET", url))
            return _OkResponse()

    monkeypatch.setattr(arxiv.time, "sleep", lambda _seconds: None)
    response = arxiv._get_with_retry(FlakyClient(), "https://export.arxiv.org/api/query")

    assert calls["n"] == failures + 1
    assert response.status_code == 200


def test_get_with_retry_retries_5xx(monkeypatch):
    statuses = [502, 503, 200]

    class FlakyClient:
        def get(self, url, **kwargs):
            return SimpleNamespace(status_code=statuses.pop(0), headers={})

    monkeypatch.setattr(arxiv.time, "sleep", lambda _seconds: None)
    response = arxiv._get_with_retry(FlakyClient(), "https://export.arxiv.org/api/query")

    assert response.status_code == 200


def test_find_paper_preserves_real_error(monkeypatch):
    class BoomClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, **kwargs):
            raise httpx.ReadTimeout("timed out", request=httpx.Request("GET", url))

    monkeypatch.setattr(arxiv.httpx, "Client", BoomClient)
    monkeypatch.setattr(arxiv.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        arxiv, "get_settings",
        lambda: SimpleNamespace(arxiv_timeout_seconds=5),
    )

    with pytest.raises(RuntimeError, match="Could not reach the arXiv API") as excinfo:
        arxiv.find_paper("Any Query", title="Some Paper Title")

    assert isinstance(excinfo.value.__cause__, httpx.ReadTimeout)

def test_query_api_requests_are_spaced_across_calls(monkeypatch):
    clock = {"now": 100.0}
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(arxiv.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(arxiv.time, "sleep", fake_sleep)
    monkeypatch.setattr(arxiv, "_api_last_request", 0.0)

    arxiv._pace_api("https://export.arxiv.org/api/query")
    clock["now"] += 1.0
    arxiv._pace_api("https://export.arxiv.org/api/query")
    # Other hosts are not paced.
    arxiv._pace_api("https://oaipmh.arxiv.org/oai")
    arxiv._pace_api("https://arxiv.org/e-print/2309.16588")

    assert sleeps == [pytest.approx(arxiv.ARXIV_API_MIN_INTERVAL_SECONDS - 1.0)]


def test_rate_limit_backs_off_longer_than_server_errors():
    limited = SimpleNamespace(status_code=429, headers={})
    failing = SimpleNamespace(status_code=503, headers={})
    assert arxiv._retry_delay_seconds(limited, 0) > arxiv._retry_delay_seconds(failing, 0)
    assert sum(arxiv._retry_delay_seconds(limited, a) for a in range(4)) >= 60
    assert arxiv._retry_delay_seconds(SimpleNamespace(status_code=429,
                                                      headers={"Retry-After": "7"}), 0) == 7


OAI_RECORD = b"""<?xml version="1.0"?><OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
<GetRecord><record><metadata><arXivRaw xmlns="http://arxiv.org/OAI/arXivRaw/">
<id>2309.16588</id>
<version version="v1"><date>Thu, 28 Sep 2023 16:45:46 GMT</date><size>5242kb</size></version>
<version version="v2"><date>Fri, 12 Apr 2024 09:38:33 GMT</date><size>6802kb</size></version>
<title>Vision Transformers Need
  Registers</title>
<authors>Timoth\\'ee Darcet, Maxime Oquab, Julien Mairal and Piotr Bojanowski</authors>
<categories>cs.CV cs.LG</categories>
<abstract>  Transformers have recently emerged.
</abstract></arXivRaw></metadata></record></GetRecord></OAI-PMH>"""


def _routed_client(monkeypatch, routes):
    requested = []

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, **kwargs):
            requested.append(url)
            for fragment, response in routes.items():
                if fragment in url:
                    return response
            raise AssertionError(url)

    monkeypatch.setattr(arxiv.httpx, "Client", Client)
    monkeypatch.setattr(arxiv.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(arxiv, "get_settings", lambda: SimpleNamespace(arxiv_timeout_seconds=5))
    return requested


def test_identifier_lookup_uses_oai_and_skips_the_query_api(monkeypatch):
    requested = _routed_client(monkeypatch, {
        "export.arxiv.org": SimpleNamespace(status_code=429, headers={}, content=b"Rate exceeded."),
        "oaipmh.arxiv.org": SimpleNamespace(status_code=200, headers={}, content=OAI_RECORD),
    })

    paper = arxiv.find_paper("2309.16588v1")

    assert paper == {
        "arxiv_id": "2309.16588v1",
        "url": "https://arxiv.org/abs/2309.16588v1",
        "pdf_url": "https://arxiv.org/pdf/2309.16588v1",
        "title": "Vision Transformers Need Registers",
        "abstract": "Transformers have recently emerged.",
        "authors": ["Timothée Darcet", "Maxime Oquab", "Julien Mairal", "Piotr Bojanowski"],
        "published": "2023-09-28",
        "categories": ["cs.CV", "cs.LG"],
    }
    assert requested == [arxiv.ARXIV_OAI_URL]


def test_identifier_lookup_falls_back_to_query_api_when_oai_fails(monkeypatch):
    feed = (b"<feed><entry><id>http://arxiv.org/abs/2309.16588v1</id>"
            b"<title>Vision Transformers Need Registers</title><summary>A.</summary>"
            b"<published>2023-09-28T00:00:00Z</published></entry></feed>")
    requested = _routed_client(monkeypatch, {
        "oaipmh.arxiv.org": SimpleNamespace(status_code=503, headers={}, content=b""),
        "export.arxiv.org": SimpleNamespace(status_code=200, headers={}, content=feed),
    })
    monkeypatch.setattr(arxiv, "ARXIV_API_MIN_INTERVAL_SECONDS", 0)

    paper = arxiv.find_paper("2309.16588v1")

    assert paper["title"] == "Vision Transformers Need Registers"
    assert requested[-1] == arxiv.ARXIV_API_URL


def test_title_search_rate_limit_has_a_clear_message(monkeypatch):
    _routed_client(monkeypatch, {
        "export.arxiv.org": SimpleNamespace(status_code=429, headers={}, content=b"Rate exceeded."),
    })
    with pytest.raises(RuntimeError, match="rate-limiting"):
        arxiv.find_paper("", title="Vision Transformers Need Registers")
