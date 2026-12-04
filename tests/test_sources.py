"""Raw sources: arXiv LaTeX e-prints, version history and OpenReview discussions.

Every HTTP call goes through a fake ``arxiv.httpx.Client``; nothing touches the network."""

import gzip
import io
import json
import tarfile
from types import SimpleNamespace

import pytest

from app import arxiv, llm
from app.document_parser import flatten_latex, latex_to_markdown

MAIN_TEX = r"""\documentclass{article}
\newcommand{\ours}{RegViT}
\newcommand{\old}[1]{}
\newcommand{\new}[1]{#1}
\begin{document}
\begin{abstract}
We study \ours{} and its artifacts.
\end{abstract}
\section{Introduction}
% a private note that never reaches the PDF
\iffalse Hidden draft paragraph. \fi
\ours\ removes \old{many }high-norm tokens \new{in every model}, as shown in Table~\ref{tab:main} \citep{darcet2023, dosovitskiy2021}.
The loss is $\mathcal{L} = \sum_i x_i$ and \emph{registers} matter.
\input{sections/method}
\appendix
\section{Extra ablations}
\begin{table}\begin{tabular}{c@{}c}a & b \\ \end{tabular}\caption{Ablation over \textbf{register count}.}\end{table}
Appendix-only evidence lives here.
\end{document}
"""
METHOD_TEX = r"""\subsection{Method}
We append four learnable tokens.\footnote{They are discarded at the output.}
"""
UNUSED_TEX = r"\section{Backup} This backup file is never included."

OAI_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><GetRecord><record><metadata>
<arXivRaw xmlns="http://arxiv.org/OAI/arXivRaw/">
<id>2309.16588</id>
<version version="v1"><date>Thu, 28 Sep 2023 16:45:46 GMT</date><size>5242kb</size></version>
<version version="v2"><date>Fri, 12 Apr 2024 09:38:33 GMT</date><size>6802kb</size></version>
<comments>ICLR 2024 oral, https://openreview.net/forum?id=2dnO3LLiJ1</comments>
</arXivRaw></metadata></record></GetRecord></OAI-PMH>"""


def _tar_gz(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _eprint() -> bytes:
    return _tar_gz({"main.tex": MAIN_TEX, "sections/method.tex": METHOD_TEX,
                    "backup.tex": UNUSED_TEX})


class FakeResponse:
    def __init__(self, status_code=200, content=b"", headers=None, payload=None):
        self.status_code = status_code
        self.content = content if payload is None else json.dumps(payload).encode()
        self.headers = headers or {}
        self._payload = payload

    def json(self):
        return self._payload if self._payload is not None else json.loads(self.content)

    def iter_bytes(self):
        for start in range(0, len(self.content), 4096):
            yield self.content[start:start + 4096]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _fake_client(monkeypatch, routes):
    """``routes`` maps a URL substring to a FakeResponse (or a callable(url, params))."""
    requests = []

    def respond(url, params=None):
        requests.append((url, params))
        for fragment, response in routes.items():
            if fragment in url:
                return response(url, params) if callable(response) else response
        raise AssertionError(f"unexpected request to {url}")

    class FakeClient:
        def __init__(self, *args, **kwargs):
            self.headers = kwargs.get("headers") or {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None, **kwargs):
            return respond(url, params)

        def stream(self, method, url, **kwargs):
            return respond(url, kwargs.get("params"))

        def post(self, url, json=None, **kwargs):
            return respond(url, json)

    monkeypatch.setattr(arxiv.httpx, "Client", FakeClient)
    monkeypatch.setattr(arxiv.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(arxiv, "get_settings", lambda: SimpleNamespace(
        arxiv_timeout_seconds=5, openreview_token="", openreview_username="",
        openreview_password=""))
    return requests


# --- LaTeX ---------------------------------------------------------------------


def test_eprint_tar_is_read_in_memory_and_flattened_from_the_main_file():
    files = arxiv.tex_files_from_eprint(_eprint())
    assert set(files) == {"main.tex", "sections/method.tex", "backup.tex"}

    flat = flatten_latex(files)
    assert "We append four learnable tokens." in flat
    assert "backup file" not in flat
    assert "private note" not in flat


def test_single_gzipped_tex_and_pdf_only_eprints():
    assert arxiv.tex_files_from_eprint(gzip.compress(MAIN_TEX.encode())) == {"main.tex": MAIN_TEX}
    assert arxiv.tex_files_from_eprint(b"%PDF-1.5 binary") == {}


def test_latex_to_markdown_keeps_appendix_citations_and_math():
    text = latex_to_markdown(flatten_latex(
        {"main.tex": MAIN_TEX, "sections/method.tex": METHOD_TEX}))

    assert "## Introduction" in text
    assert "### Method" in text
    assert "## Appendix" in text and "Appendix-only evidence lives here." in text
    # Macros expand, hidden text and comments disappear.
    assert "RegViT removes high-norm tokens in every model" in text
    assert "Hidden draft" not in text and "many" not in text
    assert "[cite: darcet2023, dosovitskiy2021]" in text
    assert "Table [tab:main]" in text
    assert r"$\mathcal{L} = \sum_i x_i$" in text
    assert "Caption: Ablation over register count." in text
    assert "(Footnote: They are discarded at the output.)" in text
    assert "c@" not in text


def test_extract_paper_prefers_latex_and_records_versions(monkeypatch):
    requests = _fake_client(monkeypatch, {
        "/e-print/": FakeResponse(content=_eprint()),
        "oaipmh.arxiv.org": FakeResponse(content=OAI_XML),
    })
    paper = {"arxiv_id": "2309.16588v1", "pdf_url": "https://arxiv.org/pdf/2309.16588v1",
             "title": "Vision Transformers Need Registers"}
    monkeypatch.setattr(arxiv, "LATEX_MIN_CHARS", 100)

    result = arxiv.extract_paper(paper)

    assert result["source_kind"] == "latex"
    assert "Appendix-only evidence lives here." in result["paper_text"]
    assert result["source_text"] == result["paper_text"]
    assert "\\documentclass" in result["latex_source"]
    assert [v["version"] for v in result["versions"]["versions"]] == ["v1", "v2"]
    assert result["versions"]["versions"][0]["date"] == "2023-09-28"
    assert "openreview.net/forum?id=2dnO3LLiJ1" in result["versions"]["comments"]
    assert requests[0][0] == "https://arxiv.org/e-print/2309.16588v1"
    assert requests[1][1]["identifier"] == "oai:arXiv.org:2309.16588"
    assert not any("/pdf/" in url for url, _ in requests)


def test_extract_paper_falls_back_to_pdf_when_eprint_has_no_latex(monkeypatch):
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(50, 50, 550, 750), "Registers fix attention maps. " * 40)
    pdf = doc.tobytes()
    doc.close()
    _fake_client(monkeypatch, {
        "/e-print/": FakeResponse(content=b"%PDF-1.5 no source uploaded"),
        "oaipmh.arxiv.org": FakeResponse(status_code=503),
        "/pdf/": FakeResponse(content=pdf, headers={"content-type": "application/pdf"}),
    })

    result = arxiv.extract_paper({"arxiv_id": "2309.16588", "title": "Registers",
                                  "pdf_url": "https://arxiv.org/pdf/2309.16588"})

    assert result["source_kind"] == "pdf"
    assert "Registers fix attention maps." in result["source_text"]
    # A versions outage does not fail extraction.
    assert result["versions"] == {"versions": [], "comments": "", "journal_ref": ""}


def test_oversized_eprint_is_refused(monkeypatch):
    _fake_client(monkeypatch, {"/e-print/": FakeResponse(content=b"x" * 10_000)})
    monkeypatch.setattr(arxiv, "EPRINT_MAX_BYTES", 5_000)
    with pytest.raises(RuntimeError, match="larger than"):
        arxiv.fetch_latex_source("2309.16588")


# --- OpenReview ----------------------------------------------------------------

FORUM = "2dnO3LLiJ1"
SEARCH = {"notes": [
    {"id": "dblp1", "forum": "dblp1", "invitations": ["DBLP.org/-/Record"],
     "content": {"title": {"value": "Vision Transformers Need Registers"}}},
    {"id": "repro", "forum": "repro", "invitations": ["TMLR/-/Submission"],
     "content": {"title": {"value": "Reproducibility Study of Vision Transformers Need Registers"}}},
    {"id": FORUM, "forum": FORUM, "cdate": 1695309238042,
     "invitations": ["ICLR.cc/2024/Conference/-/Submission"],
     "content": {"title": {"value": "Vision Transformers Need Registers"},
                 "venue": {"value": "ICLR 2024 oral"}}},
]}
FORUM_NOTES = {"notes": [
    {"id": FORUM, "forum": FORUM, "invitations": ["ICLR.cc/2024/Conference/-/Submission"],
     "signatures": ["ICLR.cc/2024/Conference/Submission3647/Authors"],
     "content": {"title": {"value": "Vision Transformers Need Registers"},
                 "venue": {"value": "ICLR 2024 oral"}}},
    {"id": "r1", "forum": FORUM, "replyto": FORUM, "cdate": 2,
     "invitations": ["ICLR.cc/2024/Conference/Submission3647/-/Official_Review"],
     "signatures": ["ICLR.cc/2024/Conference/Submission3647/Reviewer_ab12"],
     "content": {"weaknesses": {"value": "No study of why high-norm tokens appear."},
                 "rating": {"value": 8},
                 "code_of_conduct": {"value": "Yes"}}},
    {"id": "a1", "forum": FORUM, "replyto": "r1", "cdate": 3,
     "invitations": ["ICLR.cc/2024/Conference/Submission3647/-/Official_Comment"],
     "signatures": ["ICLR.cc/2024/Conference/Submission3647/Authors"],
     "content": {"comment": {"value": "We added Section 5 on the cause."}}},
    {"id": "m1", "forum": FORUM, "replyto": FORUM, "cdate": 4,
     "invitations": ["ICLR.cc/2024/Conference/Submission3647/-/Meta_Review"],
     "signatures": ["ICLR.cc/2024/Conference/Submission3647/Area_Chair_x"],
     "content": {"metareview": {"value": "Accept."}}},
    {"id": "d1", "forum": FORUM, "replyto": FORUM, "cdate": 5,
     "invitations": ["ICLR.cc/2024/Conference/Submission3647/-/Decision"],
     "signatures": ["ICLR.cc/2024/Conference/Program_Chairs"],
     "content": {"decision": {"value": "Accept (oral)"}}},
]}


def test_find_forum_keeps_only_matching_venue_submissions(monkeypatch):
    _fake_client(monkeypatch, {"/notes/search": FakeResponse(payload=SEARCH)})
    matches = arxiv.find_openreview_forum("Vision Transformers Need Registers")
    assert [m["forum_id"] for m in matches] == [FORUM]
    assert matches[0]["venue"] == "ICLR 2024 oral"


def test_fetch_discussion_groups_reviews_and_rebuttals(monkeypatch):
    _fake_client(monkeypatch, {
        "/notes/search": FakeResponse(payload=SEARCH),
        "/notes": FakeResponse(payload=FORUM_NOTES),
    })

    discussion = arxiv.fetch_openreview({"title": "Vision Transformers Need Registers"})

    assert discussion["available"] is True
    assert discussion["forum_id"] == FORUM
    assert discussion["venue"] == "ICLR 2024 oral"
    assert [n["id"] for n in discussion["reviews"]] == ["r1"]
    assert discussion["reviews"][0]["signature"] == "Reviewer_ab12"
    assert "No study of why high-norm tokens appear." in discussion["reviews"][0]["text"]
    assert "Rating: 8" in discussion["reviews"][0]["text"]
    assert "Code of conduct" not in discussion["reviews"][0]["text"]
    assert [n["id"] for n in discussion["author_responses"]] == ["a1"]
    assert [n["id"] for n in discussion["meta_reviews"]] == ["m1"]
    assert [n["id"] for n in discussion["decisions"]] == ["d1"]

    text = llm.format_discussion(discussion)
    assert "[Review by Reviewer_ab12]" in text and "[Author response by Authors]" in text
    assert llm.has_rebuttals(discussion) is True


def test_forum_link_in_arxiv_comments_skips_search(monkeypatch):
    requests = _fake_client(monkeypatch, {"/notes": FakeResponse(payload=FORUM_NOTES)})
    paper = {"title": "Anything", "versions": {"comments": "https://openreview.net/forum?id=2dnO3LLiJ1"}}
    discussion = arxiv.fetch_openreview(paper)
    assert discussion["forum_id"] == FORUM
    assert all("/search" not in url for url, _ in requests)


def test_openreview_challenge_is_reported_not_raised(monkeypatch):
    challenge = FakeResponse(status_code=403, payload={"name": "ChallengeRequiredError"})
    _fake_client(monkeypatch, {"/notes/search": FakeResponse(payload=SEARCH),
                               "/notes": challenge})

    discussion = arxiv.fetch_openreview({"title": "Vision Transformers Need Registers"})

    assert discussion["available"] is False
    assert discussion["forum_id"] == FORUM
    assert "OPENREVIEW_TOKEN" in discussion["reason"]
    assert llm.format_discussion(discussion) == ""
    assert llm.has_rebuttals(discussion) is False


def test_openreview_token_is_sent_as_bearer(monkeypatch):
    seen = {}

    def notes(url, params):
        return FakeResponse(payload=FORUM_NOTES)

    requests = _fake_client(monkeypatch, {"/notes": notes})
    monkeypatch.setattr(arxiv, "get_settings", lambda: SimpleNamespace(
        arxiv_timeout_seconds=5, openreview_token="tok-123", openreview_username="",
        openreview_password=""))
    original = arxiv.httpx.Client

    class Recording(original):
        def __init__(self, *args, **kwargs):
            seen["headers"] = kwargs.get("headers")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(arxiv.httpx, "Client", Recording)
    arxiv.fetch_openreview_discussion(FORUM)
    assert seen["headers"]["Authorization"] == "Bearer tok-123"
    assert requests


def test_no_forum_returns_none(monkeypatch):
    _fake_client(monkeypatch, {"/notes/search": FakeResponse(payload={"notes": []})})
    assert arxiv.fetch_openreview({"title": "An unreviewed preprint"}) is None
