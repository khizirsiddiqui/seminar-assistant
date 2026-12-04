import difflib
import gzip
import html
import io
import logging
import posixpath
import re
import tarfile
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

from app.config import get_settings
from app.document_parser import flatten_latex, html_to_markdown, latex_to_markdown, pdf_to_markdown

logger = logging.getLogger(__name__)

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_EPRINT_URL = "https://arxiv.org/e-print/{arxiv_id}"
ARXIV_OAI_URL = "https://oaipmh.arxiv.org/oai"
PDF_TEXT_LIMIT = 100_000
# LaTeX keeps the appendices, which the PDF path cuts with the reference list.
LATEX_TEXT_LIMIT = 200_000
LATEX_MIN_CHARS = 2_000
EPRINT_MAX_BYTES = 80 * 1024 * 1024
_TEX_FILE_MAX_BYTES = 4 * 1024 * 1024
_TEX_TOTAL_MAX_BYTES = 24 * 1024 * 1024
_TEX_MAX_MEMBERS = 20_000

_REFERENCES_HEADING_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*)?(?:\*{1,2})?(?:\d+\.?[ \t]+)?(?:references|bibliography)(?:\*{1,2})?[ \t]*:?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)


def _strip_references(text: str) -> str:
    """Cut the reference list (and any appendix after it) so the model's input budget
    goes to the paper body. Only a heading in the latter part of the text counts, so a
    table-of-contents entry or an early mention is left alone."""
    cut = None
    for match in _REFERENCES_HEADING_RE.finditer(text):
        if match.start() >= len(text) * 0.4:
            cut = match.start()
    return text[:cut].rstrip() if cut is not None else text
_ARXIV_MAX_RETRIES = 4
_ARXIV_DEFAULT_BACKOFF_SECONDS = 1.0
# arXiv throttles per client and answers 429 without Retry-After; a short backoff
# retries inside the throttle window and only extends it.
_ARXIV_RATE_LIMIT_BACKOFF_SECONDS = 5.0
_ARXIV_MAX_BACKOFF_SECONDS = 30.0
# arXiv's API terms: at most one request every three seconds. Shared by every thread
# (concurrent guides, retries) in the process.
ARXIV_API_MIN_INTERVAL_SECONDS = 3.0
_ARXIV_API_HOSTS = ("export.arxiv.org",)
_api_pacer_lock = threading.Lock()
_api_last_request = 0.0
_ARXIV_API_HEADERS = {"User-Agent": "seminar-assistant/1.0"}
_BROWSER_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/122.0.0.0 Safari/537.36"),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
_ARXIV_ID_RE = re.compile(
    r"^(?:https?://arxiv\.org/(?:abs|pdf)/)?"
    r"([0-9]{4}\.[0-9]{4,5}(?:v\d+)?|[a-z-]+(?:\.[A-Z]{2})?/[0-9]{7})"
    r"(?:\.pdf)?$",
    re.IGNORECASE,
)

def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _find(element: ET.Element | None, name: str) -> ET.Element | None:
    if element is None:
        return None
    for child in element:
        if _local_tag(child.tag) == name:
            return child
    return None


def _findall(element: ET.Element | None, name: str) -> list[ET.Element]:
    if element is None:
        return []
    return [child for child in element if _local_tag(child.tag) == name]


def _normalize(value: str) -> str:
    return " ".join("".join(ch if ch.isalnum() else " " for ch in value).split()).lower()


def _title_score(result_title: str, query_title: str) -> float:
    result = _normalize(result_title)
    query = _normalize(query_title)
    if not result or not query:
        return 0.0
    if result == query:
        return 100.0
    if result in query or query in result:
        return 70.0
    return difflib.SequenceMatcher(None, result, query).ratio() * 100


_ID_PATTERN = re.compile(
    r"^(?:[0-9]{4}\.[0-9]{4,5}|[a-z-]+(?:\.[A-Z]{2})?/[0-9]{7})(?:v\d+)?$",
    re.IGNORECASE,
)

_META_TAG_RE = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)
_META_ATTR_RE = re.compile(
    r"""([A-Za-z][\w:.-]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""",
    re.IGNORECASE,
)
_MONTH_NAMES = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12,
}


def _meta_attrs(tag: str) -> dict[str, str]:
    attrs = {}
    for match in _META_ATTR_RE.finditer(tag):
        key = match.group(1).lower()
        value = html.unescape(
            (match.group(2) or match.group(3) or match.group(4) or "").strip()
        )
        if key not in attrs:
            attrs[key] = value
    return attrs


def _format_author_name(value: str) -> str:
    value = value.strip()
    if "," in value:
        parts = [part.strip() for part in value.split(",", 1)]
        if len(parts) == 2 and parts[1]:
            return f"{parts[1]} {parts[0]}"
    return value


def _split_meta_list(value: str) -> list[str]:
    return [part.strip() for part in re.split(r"[;,]", value) if part.strip()]


def _dedupe(values: list[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        value = value.strip()
        key = value.lower()
        if value and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _normalize_meta_date(value: str) -> str:
    value = value.strip()
    match = re.search(r"(\d{4})[-/](\d{1,2})(?:[-/](\d{1,2}))?", value)
    if match:
        year, month, day = match.group(1), int(match.group(2)), match.group(3)
        base = f"{year}-{month:02d}"
        return f"{base}-{int(day):02d}" if day else base
    match = re.search(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", value)
    if match:
        day, month_name, year = int(match.group(1)), match.group(2).lower(), match.group(3)
        month = _MONTH_NAMES.get(month_name)
        if month:
            return f"{year}-{month:02d}-{day:02d}"
    return value


def _extract_html_metadata(html: str) -> dict:
    """Pull bibliographic metadata from common publisher <meta> tags."""
    meta: dict[str, list[str]] = {}
    for tag in _META_TAG_RE.findall(html):
        attrs = _meta_attrs(tag)
        name = (attrs.get("name") or attrs.get("property") or "").lower()
        content = attrs.get("content", "").strip()
        if name and content:
            meta.setdefault(name, []).append(content)

    authors: list[str] = []
    for value in meta.get("citation_author", []):
        authors.append(_format_author_name(value))
    if not authors:
        for value in meta.get("dc.creator", []):
            for part in re.split(r";", value):
                part = part.strip()
                if part:
                    authors.append(_format_author_name(part))
    authors = _dedupe(authors)

    published = ""
    for key in ("citation_online_date", "citation_publication_date", "dc.date",
                "prism.publicationdate", "article:published_time"):
        values = meta.get(key)
        if values:
            published = _normalize_meta_date(values[0])
            if published:
                break

    categories: list[str] = []
    for key in ("dc.subject", "citation_keywords", "keywords"):
        for value in meta.get(key, []):
            categories.extend(_split_meta_list(value))
    categories = _dedupe(categories)

    return {
        "authors": authors,
        "published": published,
        "categories": categories,
    }


def _paper_id_from_query(query: str) -> str | None:
    match = _ARXIV_ID_RE.match(query)
    if match:
        return match.group(1)

    lowered = query.lower()
    if not (lowered.startswith("https://arxiv.org/pdf/")
            or lowered.startswith("http://arxiv.org/pdf/")):
        return None

    tail = query.split("/pdf/", 1)[1]
    tail = re.split(r"[?#]", tail, maxsplit=1)[0]
    tail = tail.rstrip("/")
    if tail.lower().endswith(".pdf"):
        tail = tail[:-4]
    if _ID_PATTERN.fullmatch(tail):
        return tail
    return None


def _retry_delay_seconds(response, attempt: int) -> float:
    """Delay before retrying a rate-limited request.

    Prefers the server's Retry-After header; otherwise backs off exponentially.
    """
    headers = getattr(response, "headers", None)
    if headers:
        retry_after = headers.get("Retry-After")
        if retry_after is not None:
            try:
                seconds = float(retry_after)
                if seconds >= 0:
                    return min(seconds, _ARXIV_MAX_BACKOFF_SECONDS)
            except (TypeError, ValueError):
                pass
    base = (_ARXIV_RATE_LIMIT_BACKOFF_SECONDS
            if getattr(response, "status_code", None) == 429
            else _ARXIV_DEFAULT_BACKOFF_SECONDS)
    return min(base * (2 ** attempt), _ARXIV_MAX_BACKOFF_SECONDS)


def _pace_api(url: str) -> None:
    """Space requests to arXiv's query API at least ``ARXIV_API_MIN_INTERVAL_SECONDS``
    apart across the whole process. Other hosts (OAI-PMH, e-prints, PDFs) are not paced."""
    global _api_last_request
    if not any(host in url for host in _ARXIV_API_HOSTS):
        return
    with _api_pacer_lock:
        wait = _api_last_request + ARXIV_API_MIN_INTERVAL_SECONDS - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _api_last_request = time.monotonic()


def _get_with_retry(client, url: str, **kwargs):
    """Perform an HTTP GET, retrying transient failures with backoff.

    Retries on HTTP 429 (rate limit), 5xx server errors, and transport-level
    failures (connection errors, read/connect timeouts) up to
    ``_ARXIV_MAX_RETRIES`` times.
    """
    response = None
    last_exc: Exception | None = None
    for attempt in range(_ARXIV_MAX_RETRIES + 1):
        _pace_api(url)
        try:
            response = client.get(url, **kwargs)
        except httpx.TransportError as exc:
            last_exc = exc
            if attempt >= _ARXIV_MAX_RETRIES:
                raise
            logger.warning(
                "arXiv request attempt %d/%d failed: %s",
                attempt + 1, _ARXIV_MAX_RETRIES + 1, exc,
            )
            time.sleep(_retry_delay_seconds(None, attempt))
            continue

        status = response.status_code
        if (status == 429 or status >= 500) and attempt < _ARXIV_MAX_RETRIES:
            time.sleep(_retry_delay_seconds(response, attempt))
            continue
        return response

    if last_exc is not None:
        raise last_exc
    return response


def is_pdf_url(value: str) -> bool:
    return bool(re.search(r"\.pdf(?:[/?#].*)?$", (value or "").strip().lower()))


def is_article_url(value: str) -> bool:
    """True for external article URLs (HTML or PDF) that should be fetched directly.

    arXiv IDs / abs / pdf URLs are excluded because those go through the arXiv API.
    """
    value = (value or "").strip()
    if not re.match(r"^https?://", value, re.IGNORECASE):
        return False
    if "arxiv.org" in value.lower():
        return False
    return _paper_id_from_query(value) is None


def _parse_entry(entry: ET.Element) -> dict:
    title_node = _find(entry, "title")
    summary_node = _find(entry, "summary")
    id_node = _find(entry, "id")
    published_node = _find(entry, "published")

    title = (title_node.text or "").strip() if title_node is not None else ""
    abstract = (summary_node.text or "").strip() if summary_node is not None else ""
    entry_id = (id_node.text or "").strip() if id_node is not None else ""
    published = (published_node.text or "").strip() if published_node is not None else ""

    arxiv_id = ""
    if "/abs/" in entry_id:
        arxiv_id = entry_id.split("/abs/", 1)[1].split("?", 1)[0].strip()
    elif entry_id:
        arxiv_id = entry_id.rsplit("/", 1)[-1].split("?", 1)[0].strip()

    pdf_url = ""
    for link in _findall(entry, "link"):
        if (link.get("title") or "").lower() == "pdf":
            pdf_url = (link.get("href") or "").strip()
            break

    authors = []
    for author in _findall(entry, "author"):
        name_node = _find(author, "name")
        if name_node is not None and (name_node.text or "").strip():
            authors.append(name_node.text.strip())

    categories = [
        category.get("term", "").strip()
        for category in _findall(entry, "category")
        if category.get("term")
    ]

    return {
        "arxiv_id": arxiv_id,
        "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else "",
        "pdf_url": pdf_url,
        "title": title,
        "abstract": abstract,
        "authors": authors,
        "published": published[:10] if published else "",
        "categories": categories,
    }


def _paper_by_identifier(paper_id: str) -> dict | None:
    """Resolve an arXiv ID through OAI-PMH. Its host is separate from the query API,
    which throttles hard (429 without Retry-After) and sometimes hangs, so ID lookups
    only fall back to the query API when OAI has no record or fails."""
    try:
        return _paper_from_oai(paper_id)
    except Exception:
        logger.warning("arXiv OAI lookup failed for %s; trying the query API", paper_id,
                       exc_info=True)
        return None


def find_paper(query: str, title: str = "", presenter: str = "") -> dict | None:
    query = (query or "").strip()
    s = get_settings()
    params: dict[str, str | int] = {"max_results": 1}
    paper_id = _paper_id_from_query(query)
    is_identifier = paper_id is not None

    if is_identifier:
        paper = _paper_by_identifier(paper_id)
        if paper is not None:
            return paper
        params["id_list"] = paper_id
    else:
        if not title.strip():
            return None
        params["search_query"] = f'ti:"{title.strip()}"'
        params["start"] = 0
        params["max_results"] = 5

    try:
        with httpx.Client(timeout=s.arxiv_timeout_seconds,
                          headers=_ARXIV_API_HEADERS) as client:
            response = _get_with_retry(client, ARXIV_API_URL, params=params)
    except Exception as exc:
        logger.error("arXiv API request failed: %s", exc, exc_info=True)
        raise RuntimeError("Could not reach the arXiv API.") from exc

    if response.status_code < 200 or response.status_code >= 300:
        if response.status_code == 429:
            raise RuntimeError("arXiv is rate-limiting requests right now (HTTP 429). "
                               "Wait a minute and try again, or paste the arXiv ID.")
        raise RuntimeError(f"arXiv request failed: HTTP {response.status_code}")

    try:
        root = ET.fromstring(response.content)
    except ET.ParseError:
        raise RuntimeError("Could not parse the arXiv response.") from None

    raw_root = root if _local_tag(root.tag) == "entry" else root
    entries = (
        [raw_root]
        if _local_tag(raw_root.tag) == "entry"
        else [entry for entry in raw_root if _local_tag(entry.tag) == "entry"]
    )

    candidates = []
    for entry in entries:
        paper = _parse_entry(entry)
        if is_identifier and paper.get("arxiv_id", "").split("v", 1)[0] == paper_id.split("v", 1)[0]:
            paper["score"] = 100.0
        else:
            paper["score"] = _title_score(paper.get("title", ""), title)
        normalized_presenter = _normalize(presenter)
        if normalized_presenter:
            author_names = " ".join(_normalize(a) for a in paper.get("authors", []))
            if normalized_presenter in author_names:
                paper["score"] += 10
        candidates.append(paper)

    if not candidates:
        return None

    best = max(candidates, key=lambda paper: paper["score"])
    if best["score"] < 65:
        return None

    best.pop("score", None)
    return best


def _titles_match(extracted: str, expected: str) -> bool:
    return bool(extracted and expected and _title_score(extracted, expected) >= 65)


def _looks_like_html(body: bytes, content_type: str) -> bool:
    if "text/html" in content_type:
        return True
    return body.lstrip().startswith(b"<")


def _extract_pdf_or_html(paper: dict) -> dict:
    pdf_url = paper.get("pdf_url")
    if not pdf_url:
        raise RuntimeError("arXiv paper is missing a PDF URL.")
    s = get_settings()
    try:
        with httpx.Client(timeout=s.arxiv_timeout_seconds,
                          headers=_BROWSER_HEADERS,
                          follow_redirects=True) as client:
            response = _get_with_retry(client, pdf_url)
    except Exception as exc:
        logger.error("arXiv PDF download failed: %s", exc, exc_info=True)
        raise RuntimeError("Could not download the arXiv PDF.") from exc

    if response.status_code < 200 or response.status_code >= 300:
        raise RuntimeError(f"arXiv PDF request failed: HTTP {response.status_code}")

    headers = getattr(response, "headers", {}) or {}
    content_type = (headers.get("content-type") or "").lower()
    html_metadata: dict | None = None
    try:
        parsed = pdf_to_markdown(response.content)
    except Exception as exc:
        if _looks_like_html(response.content, content_type):
            html = response.content.decode("utf-8", errors="replace")
            html_result = html_to_markdown(response.content, url=pdf_url)
            text = _strip_references(html_result["markdown"])
            if len(text) < 500:
                raise RuntimeError(
                    f"Downloaded file is not a readable PDF (content-type: {content_type or 'unknown'})."
                ) from None
            expected_title = (paper.get("title") or "").strip()
            html_title = html_result["title"]
            if expected_title and html_title and not _titles_match(html_title, expected_title):
                raise RuntimeError(
                    f"HTML article title \"{html_title}\" does not match the scheduled "
                    f"paper title \"{expected_title}\"."
                )
            html_metadata = _extract_html_metadata(html)
        else:
            raise RuntimeError(
                f"Downloaded file is not a readable PDF (content-type: {content_type or 'unknown'})."
            ) from exc
    else:
        text = _strip_references(parsed["markdown"])
        if len(text) < 500:
            raise RuntimeError("Could not extract enough text from the arXiv PDF.")
        if parsed["pages_needing_ocr"]:
            pages = ", ".join(map(str, parsed["pages_needing_ocr"]))
            text += f"\n\n[Note: text extraction is incomplete for PDF pages {pages}.]"

    paper_text = text[:PDF_TEXT_LIMIT]
    result = dict(paper)
    result["paper_text"] = paper_text
    result["paper_text_truncated"] = len(text) > PDF_TEXT_LIMIT
    result["source_text"] = text
    result["source_kind"] = "html" if html_metadata is not None else "pdf"
    if html_metadata:
        result["html_metadata"] = html_metadata
    return result


# --- arXiv LaTeX e-print and version history ---------------------------------


def _bare_arxiv_id(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", (arxiv_id or "").strip())


def _download_capped(url: str, max_bytes: int, headers: dict | None = None) -> bytes:
    s = get_settings()
    with httpx.Client(timeout=s.arxiv_timeout_seconds, headers=headers or _ARXIV_API_HEADERS,
                      follow_redirects=True) as client:
        with client.stream("GET", url) as response:
            if response.status_code < 200 or response.status_code >= 300:
                raise RuntimeError(f"HTTP {response.status_code} for {url}")
            chunks = []
            total = 0
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    raise RuntimeError(f"{url} is larger than {max_bytes} bytes.")
                chunks.append(chunk)
    return b"".join(chunks)


def tex_files_from_eprint(data: bytes) -> dict[str, str]:
    """Read the ``.tex`` files of an e-print in memory (nothing touches the disk).

    An e-print is a gzipped tar of the sources, a single gzipped ``.tex`` file, or a
    PDF when the authors uploaded no source; the last yields no files. Member sizes,
    counts and total bytes are capped because the archive is untrusted."""
    files: dict[str, str] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
            total = 0
            for count, member in enumerate(archive):
                if count >= _TEX_MAX_MEMBERS:
                    break
                if not member.isfile() or not member.name.lower().endswith(".tex"):
                    continue
                if member.size > _TEX_FILE_MAX_BYTES or total + member.size > _TEX_TOTAL_MAX_BYTES:
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                total += member.size
                name = posixpath.normpath(member.name.lstrip("/"))
                files[name] = handle.read().decode("utf-8", errors="replace")
        return files
    except tarfile.TarError:
        pass
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as handle:
            raw = handle.read(_TEX_FILE_MAX_BYTES + 1)
    except (OSError, EOFError):
        raw = data
    if raw.startswith(b"%PDF") or len(raw) > _TEX_FILE_MAX_BYTES:
        return {}
    text = raw.decode("utf-8", errors="replace")
    if "\\documentclass" in text:
        return {"main.tex": text}
    return {}


def fetch_latex_source(arxiv_id: str) -> str | None:
    """Download an arXiv e-print and return its flattened LaTeX, or ``None`` when the
    paper has no usable LaTeX source."""
    url = ARXIV_EPRINT_URL.format(arxiv_id=arxiv_id.strip())
    data = _download_capped(url, EPRINT_MAX_BYTES)
    return flatten_latex(tex_files_from_eprint(data))


def _oai_text(element: ET.Element | None, name: str) -> str:
    node = _find(element, name)
    return " ".join((node.text or "").split()) if node is not None else ""


def _fetch_oai_record(arxiv_id: str) -> ET.Element | None:
    """The OAI-PMH ``arXivRaw`` record, served by a different host than the query API
    (which throttles hard), so it also backs up identifier lookups."""
    s = get_settings()
    params = {"verb": "GetRecord", "metadataPrefix": "arXivRaw",
              "identifier": f"oai:arXiv.org:{_bare_arxiv_id(arxiv_id)}"}
    with httpx.Client(timeout=s.arxiv_timeout_seconds, headers=_ARXIV_API_HEADERS,
                      follow_redirects=True) as client:
        response = _get_with_retry(client, ARXIV_OAI_URL, params=params)
    if response.status_code < 200 or response.status_code >= 300:
        raise RuntimeError(f"arXiv OAI request failed: HTTP {response.status_code}")
    root = ET.fromstring(response.content)
    return next((el for el in root.iter() if _local_tag(el.tag) == "arXivRaw"), None)


_TEX_ACCENTS = {"'": "\u0301", "`": "\u0300", '"': "\u0308", "^": "\u0302", "~": "\u0303",
                "c": "\u0327", "v": "\u030c", "=": "\u0304", ".": "\u0307", "u": "\u0306",
                "H": "\u030b", "r": "\u030a"}


def _detex_name(value: str) -> str:
    """``Timoth\\'ee`` -> ``Timothée`` for the accent commands arXiv metadata uses."""
    import unicodedata

    value = re.sub(r"\\(['`\"^~=.]|[cvuHr](?=[{ ]))\s*\{?([A-Za-z])\}?",
                   lambda m: m.group(2) + _TEX_ACCENTS[m.group(1)], value)
    value = re.sub(r"\\[A-Za-z]+\s*", "", value).replace("{", "").replace("}", "")
    return unicodedata.normalize("NFC", " ".join(value.split()))


def _paper_from_oai(arxiv_id: str) -> dict | None:
    record = _fetch_oai_record(arxiv_id)
    if record is None:
        return None
    versions = [node.get("version", "") for node in _findall(record, "version")]
    first_date = _oai_text(_find(record, "version"), "date") if versions else ""
    try:
        published = parsedate_to_datetime(first_date).date().isoformat()
    except (TypeError, ValueError):
        published = ""
    authors = [_detex_name(name) for name in
               re.split(r",\s*|\s+and\s+", _oai_text(record, "authors")) if name.strip()]
    pdf_id = arxiv_id.strip()
    return {
        "arxiv_id": pdf_id,
        "url": f"https://arxiv.org/abs/{pdf_id}",
        "pdf_url": f"https://arxiv.org/pdf/{pdf_id}",
        "title": _detex_name(_oai_text(record, "title")),
        "abstract": " ".join((_find(record, "abstract").text or "").split())
                    if _find(record, "abstract") is not None else "",
        "authors": authors,
        "published": published,
        "categories": _oai_text(record, "categories").split(),
    }


def fetch_versions(arxiv_id: str) -> dict:
    """Version history from arXiv's OAI-PMH ``arXivRaw`` record.

    Returns ``{"versions": [{"version", "date", "size"}], "comments", "journal_ref"}``.
    The author comments often name the venue or link the OpenReview forum."""
    record = _fetch_oai_record(arxiv_id)
    if record is None:
        return {"versions": [], "comments": "", "journal_ref": ""}
    versions = []
    for node in _findall(record, "version"):
        raw_date = _oai_text(node, "date")
        try:
            date = parsedate_to_datetime(raw_date).date().isoformat()
        except (TypeError, ValueError):
            date = raw_date
        versions.append({"version": node.get("version", ""), "date": date,
                         "size": _oai_text(node, "size")})
    return {"versions": versions, "comments": _oai_text(record, "comments"),
            "journal_ref": _oai_text(record, "journal-ref")}


def extract_paper(paper: dict) -> dict:
    """Fetch the paper's text. For arXiv papers the LaTeX e-print comes first (it keeps
    the appendices and has exact wording); the PDF is the fallback. The result carries
    ``paper_text`` (what the model reads, capped), ``source_text`` (the full text that
    quotes are verified against), ``source_kind`` and, for arXiv, ``versions``."""
    arxiv_id = (paper.get("arxiv_id") or "").strip()
    result = None
    if arxiv_id:
        latex = None
        try:
            latex = fetch_latex_source(arxiv_id)
        except Exception:
            logger.warning("arXiv e-print for %s unavailable; using the PDF", arxiv_id,
                           exc_info=True)
        text = latex_to_markdown(latex) if latex else ""
        if len(text) >= LATEX_MIN_CHARS:
            result = dict(paper)
            result["paper_text"] = text[:LATEX_TEXT_LIMIT]
            result["paper_text_truncated"] = len(text) > LATEX_TEXT_LIMIT
            result["source_text"] = text
            result["source_kind"] = "latex"
            result["latex_source"] = latex
        elif latex:
            logger.warning("arXiv e-print for %s gave too little text; using the PDF", arxiv_id)
    if result is None:
        result = _extract_pdf_or_html(paper)
    if arxiv_id:
        try:
            result["versions"] = fetch_versions(arxiv_id)
        except Exception:
            logger.warning("Could not fetch arXiv versions for %s", arxiv_id, exc_info=True)
            result["versions"] = {"versions": [], "comments": "", "journal_ref": ""}
    return result


# --- OpenReview reviews and rebuttals ------------------------------------------

OPENREVIEW_API_V2 = "https://api2.openreview.net"
OPENREVIEW_API_V1 = "https://api.openreview.net"
OPENREVIEW_TITLE_MIN_SCORE = 90.0
_OPENREVIEW_FORUM_RE = re.compile(
    r"openreview\.net/(?:forum|pdf)\?(?:[^\s#\"'<>]*?&)?id=([A-Za-z0-9_-]+)")
_OPENREVIEW_SKIP_FIELDS = {"code_of_conduct", "flag_for_ethics_review", "first_time_reviewer",
                           "details_of_ethics_concerns", "title", "pdf", "supplementary_material",
                           "license", "venue", "venueid", "_bibtex", "paperhash"}
_openreview_token: str | None = None
_openreview_token_guard = threading.Lock()


class OpenReviewUnavailable(RuntimeError):
    """OpenReview refused the request (login required or a challenge); user-facing."""


def openreview_forum_id(*texts: str) -> str | None:
    for text in texts:
        match = _OPENREVIEW_FORUM_RE.search(text or "")
        if match:
            return match.group(1)
    return None


def _openreview_headers() -> dict:
    """Bearer token from ``OPENREVIEW_TOKEN``, or one obtained by logging in with
    ``OPENREVIEW_USERNAME``/``OPENREVIEW_PASSWORD`` (cached for the process)."""
    global _openreview_token
    s = get_settings()
    headers = dict(_ARXIV_API_HEADERS)
    headers["Accept"] = "application/json"
    token = s.openreview_token.strip()
    if not token and s.openreview_username and s.openreview_password:
        with _openreview_token_guard:
            if _openreview_token is None:
                with httpx.Client(timeout=s.arxiv_timeout_seconds, headers=headers) as client:
                    response = client.post(f"{OPENREVIEW_API_V2}/login",
                                           json={"id": s.openreview_username,
                                                 "password": s.openreview_password})
                if response.status_code != 200:
                    raise OpenReviewUnavailable(
                        f"OpenReview login failed (HTTP {response.status_code}).")
                _openreview_token = response.json().get("token") or ""
            token = _openreview_token
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _openreview_get(base: str, path: str, params: dict) -> dict:
    s = get_settings()
    with httpx.Client(timeout=s.arxiv_timeout_seconds, headers=_openreview_headers()) as client:
        response = _get_with_retry(client, f"{base}{path}", params=params)
    if response.status_code == 403:
        try:
            name = response.json().get("name", "")
        except ValueError:
            name = ""
        if name == "ChallengeRequiredError":
            raise OpenReviewUnavailable(
                "OpenReview requires a verified client for this request; set OPENREVIEW_TOKEN "
                "(or OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD) to fetch reviews.")
        raise OpenReviewUnavailable("OpenReview denied access to this forum (HTTP 403).")
    if response.status_code == 404:
        return {}
    if response.status_code < 200 or response.status_code >= 300:
        raise RuntimeError(f"OpenReview request failed: HTTP {response.status_code}")
    return response.json()


def _or_value(value):
    """API v2 wraps every content field as ``{"value": ...}``; v1 does not."""
    if isinstance(value, dict) and "value" in value:
        return value["value"]
    return value


def _or_invitations(note: dict) -> list[str]:
    invitations = list(note.get("invitations") or [])
    if note.get("invitation"):
        invitations.append(note["invitation"])
    return invitations


def _is_submission(note: dict) -> bool:
    invitations = _or_invitations(note)
    if any(inv.startswith(("DBLP.org", "OpenReview.net/Public_Article")) for inv in invitations):
        return False
    return any(re.search(r"/-/(?:Blind_)?Submission$", inv) for inv in invitations)


def find_openreview_forum(title: str) -> list[dict]:
    """Venue submissions whose title matches ``title``, newest first (API v2, then v1).

    DBLP mirror records and reproducibility studies with a longer title are excluded."""
    title = (title or "").strip()
    if not title:
        return []
    params = {"term": title, "type": "terms", "content": "title", "source": "forum",
              "limit": 20}
    for base in (OPENREVIEW_API_V2, OPENREVIEW_API_V1):
        notes = _openreview_get(base, "/notes/search", params).get("notes") or []
        matches = []
        for note in notes:
            note_title = _or_value((note.get("content") or {}).get("title")) or ""
            if not _is_submission(note) or not isinstance(note_title, str):
                continue
            if _title_score(note_title, title) < OPENREVIEW_TITLE_MIN_SCORE:
                continue
            matches.append({"forum_id": note.get("forum") or note.get("id"), "api": base,
                            "title": note_title,
                            "venue": _or_value((note.get("content") or {}).get("venue")) or "",
                            "cdate": note.get("cdate") or note.get("tcdate") or 0})
        if matches:
            return sorted(matches, key=lambda m: m["cdate"], reverse=True)
    return []


def _note_text(content: dict) -> str:
    parts = []
    for key, raw in content.items():
        if key in _OPENREVIEW_SKIP_FIELDS:
            continue
        value = _or_value(raw)
        if isinstance(value, (int, float)):
            value = str(value)
        if not isinstance(value, str) or not value.strip():
            continue
        parts.append(f"{key.replace('_', ' ').capitalize()}: {value.strip()}")
    return "\n\n".join(parts)


def _note_kind(note: dict) -> str:
    invitations = " ".join(_or_invitations(note))
    signatures = " ".join(note.get("signatures") or [])
    if re.search(r"/-/Meta_Review\b", invitations):
        return "meta_reviews"
    if re.search(r"/-/Decision\b", invitations):
        return "decisions"
    if re.search(r"/-/(?:Official_)?Review\b", invitations):
        return "reviews"
    if re.search(r"/Authors$", signatures) or re.search(r"/Authors\s", signatures):
        return "author_responses"
    if re.search(r"Reviewer", signatures):
        return "reviewer_comments"
    return "comments"


def fetch_openreview_discussion(forum_id: str, api: str = OPENREVIEW_API_V2) -> dict:
    """All public notes of a forum, grouped into reviews, author responses (rebuttals),
    reviewer follow-ups, meta-reviews, decisions and other comments."""
    notes = []
    for base in (api, OPENREVIEW_API_V1 if api == OPENREVIEW_API_V2 else OPENREVIEW_API_V2):
        notes = _openreview_get(base, "/notes", {"forum": forum_id, "limit": 1000}).get("notes") or []
        if notes:
            api = base
            break
    discussion = {
        "forum_id": forum_id,
        "url": f"https://openreview.net/forum?id={forum_id}",
        "api": api,
        "available": True,
        "venue": "",
        "reviews": [], "author_responses": [], "reviewer_comments": [],
        "meta_reviews": [], "decisions": [], "comments": [],
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }
    for note in sorted(notes, key=lambda n: n.get("cdate") or n.get("tcdate") or 0):
        content = note.get("content") or {}
        if note.get("id") == forum_id:
            discussion["venue"] = _or_value(content.get("venue")) or ""
            continue
        text = _note_text(content)
        if not text:
            continue
        signature = ((note.get("signatures") or [""])[0]).rsplit("/", 1)[-1]
        discussion[_note_kind(note)].append({
            "id": note.get("id", ""), "replyto": note.get("replyto", ""),
            "signature": signature, "text": text,
        })
    return discussion


def fetch_openreview(paper: dict, query: str = "") -> dict | None:
    """Find the paper's OpenReview forum and fetch its discussion.

    The forum comes from an OpenReview link in the query, paper URL or arXiv comments,
    otherwise from a title search. Returns ``None`` when the paper has no forum, and a
    record with ``available: False`` and a ``reason`` when the forum exists but its
    reviews cannot be read (for example without credentials)."""
    comments = ((paper.get("versions") or {}).get("comments") or "")
    forum_id = openreview_forum_id(query, paper.get("url", ""), paper.get("pdf_url", ""),
                                   comments)
    candidates = ([{"forum_id": forum_id, "api": OPENREVIEW_API_V2}] if forum_id
                  else find_openreview_forum(paper.get("title", ""))[:3])
    if not candidates:
        return None
    last = None
    for candidate in candidates:
        try:
            discussion = fetch_openreview_discussion(candidate["forum_id"], candidate["api"])
        except OpenReviewUnavailable as exc:
            return {"forum_id": candidate["forum_id"],
                    "url": f"https://openreview.net/forum?id={candidate['forum_id']}",
                    "available": False, "reason": str(exc)}
        if candidate.get("venue") and not discussion["venue"]:
            discussion["venue"] = candidate["venue"]
        if discussion["reviews"]:
            return discussion
        last = last or discussion
    return last
