import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from urllib.parse import urlparse

import bleach
import markdown as markdown_lib
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from markupsafe import Markup
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from app import arxiv, llm, parts, questions, storage
from app import state as sm
from app.config import (
    LOCKED_SOURCES,
    SETTING_FIELDS,
    get_settings,
    load_saved_settings,
    locked_fields,
    setting_sources,
    update_saved_settings,
)
from app.extract import extract_text
from app.ics import build_calendar

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

logger = logging.getLogger("seminar.main")

app = FastAPI(title="Seminar Assistant")
templates = Jinja2Templates(directory="templates")

_MD_EXTENSIONS = ["fenced_code", "sane_lists"]
_ALLOWED_TAGS = [
    "p", "br", "strong", "em", "b", "i", "code", "pre",
    "ul", "ol", "li", "blockquote", "a", "h4", "h5", "h6", "hr",
]
_ALLOWED_ATTRS = {"a": ["href", "title", "rel", "target"]}


def render_markdown(text: str) -> str:
    if not text:
        return ""
    html = markdown_lib.markdown(text, extensions=_MD_EXTENSIONS)
    cleaned = bleach.clean(
        html,
        tags=_ALLOWED_TAGS,
        attributes=_ALLOWED_ATTRS,
        protocols=["http", "https", "mailto"],
    )
    return Markup(cleaned)


templates.env.filters["markdown"] = render_markdown

LINK_TEXT_LIMIT = 20_000
MAX_CHAT_LINKS = 5
MAX_CHAT_MESSAGE_CHARS = 4_000


class _ChatContextError(Exception):
    """Raised when no usable chat context can be assembled for a request."""


def _chat_links_json(links: list[dict]) -> list[dict]:
    return [{"url": link.get("url", ""), "title": link.get("title", ""),
             "chars": len(link.get("text") or ""),
             "truncated": bool(link.get("truncated"))}
            for link in links]


def _chat_messages_json(messages: list[dict]) -> list[dict]:
    return [{"role": message.get("role", "assistant"),
             "content": message.get("content", ""),
             "html": (str(render_markdown(message.get("content", "")))
                      if message.get("role") == "assistant" else "")}
            for message in messages]


@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html",
                                      context={"current_year": date.today().year,
                                               "recent": _session_summaries()[:3]})


@app.post("/parse")
async def parse(request: Request,
                file: UploadFile | None = File(None),
                pasted_text: str = Form(""),
                venue: str = Form(""),
                assume_year: int | None = Form(None),
                start_time: str = Form("14:15"),
                end_time: str = Form("15:45"),
                course_title: str = Form("")):
    if file is not None and file.filename:
        text = extract_text(file.file, file.filename, file.content_type or "")
        source_filename = file.filename
    elif pasted_text.strip():
        text = pasted_text
        source_filename = "pasted-text"
    else:
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=422,
            context={"message": "Please upload a file or paste the schedule text."})

    if not venue.strip() or not start_time or not end_time:
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=422,
            context={"message": "Venue, start time and end time are required."})

    try:
        parsed = llm.parse_schedule(text, assume_year=assume_year)
    except Exception as e:  # surface API errors to the user
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=502,
            context={"message": f"LLM parsing failed: {e}"})

    guessed_course_title = parsed.get("course_title") or ""
    rows = parsed.get("sessions", [])
    if not rows:
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=422,
            context={"message": "No sessions could be parsed from the input. "
                                "Please check the schedule text and try again."})

    sid = storage.create_session(raw_text=text, venue=venue.strip(),
                                 start_time=start_time, end_time=end_time,
                                 source_filename=source_filename,
                                 course_title=(course_title.strip() or guessed_course_title))
    storage.save_parsed(sid, rows)
    return RedirectResponse(f"/confirm/{sid}", status_code=303)


@app.get("/confirm/{sid}")
async def confirm(request: Request, sid: str):
    try:
        meta = storage.get_session(sid)
        rows = storage.load_parsed(sid)
    except FileNotFoundError:
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=404,
            context={"message": f"Session {sid} not found."})
    return templates.TemplateResponse(request=request, name="confirm.html",
                                      context={"sid": sid, "rows": rows, "meta": meta})


@app.post("/generate/{sid}")
async def generate(request: Request, sid: str,
                   venue: str = Form(""),
                   start_time: str = Form("14:15"),
                   end_time: str = Form("15:45"),
                   course_title: str = Form("")):
    try:
        rows = storage.load_parsed(sid)
    except FileNotFoundError:
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=404,
            context={"message": f"Session {sid} not found."})

    form = await request.form()
    indexes = [int(v) for v in form.getlist("row_index") if v.isdigit()]
    selected = [rows[i] for i in indexes if 0 <= i < len(rows)]

    if not selected:
        meta = storage.get_session(sid)
        return templates.TemplateResponse(
            request=request, name="confirm.html", status_code=422,
            context={"sid": sid, "rows": rows, "meta": meta,
                     "error": "Select at least one session."})

    storage.update_session_meta(sid, venue=venue.strip(), start_time=start_time,
                                end_time=end_time, course_title=course_title.strip())
    ics_text = build_calendar(selected, venue=venue.strip(), start_time=start_time,
                              end_time=end_time, course_title=course_title.strip())
    # selected.json is the stage marker for "calendar generated", so write the
    # calendar first: the marker must never appear before the ics is durable.
    storage.save_ics(sid, ics_text)
    storage.save_selection(sid, selected)
    return RedirectResponse(f"/session/{sid}", status_code=303)


@app.get("/result/{sid}")
async def result(sid: str):
    return RedirectResponse(f"/session/{sid}", status_code=303)


@app.get("/download/{sid}")
async def download(sid: str):
    try:
        ics_text = storage.load_ics(sid)
    except FileNotFoundError:
        return Response(content="Session not found", status_code=404)
    return Response(content=ics_text, media_type="text/calendar",
                    headers={"Content-Disposition": f'attachment; filename="seminar-{sid}.ics"'})


async def _load_prepare_row(sid: str, row_index: int) -> tuple[list[dict], dict, str | None]:
    try:
        rows = storage.load_selection(sid)
    except FileNotFoundError:
        return [], {}, f"Session {sid} not found."
    if not (0 <= row_index < len(rows)):
        return [], {}, f"Row {row_index} not found."
    return rows, rows[row_index], None


def _openreview_summary(discussion: dict | None) -> dict | None:
    if not discussion:
        return None
    summary = {key: discussion.get(key) for key in ("forum_id", "url", "venue", "available",
                                                     "reason") if discussion.get(key) is not None}
    for key in ("reviews", "author_responses", "meta_reviews"):
        summary[key] = len(discussion.get(key) or [])
    return summary


def _source_text(paper: dict) -> str:
    """The full, untruncated text quotes are verified against."""
    return paper.get("source_text") or paper.get("paper_text") or ""


def _fetch_discussion(paper: dict, query: str) -> dict | None:
    """OpenReview reviews and rebuttals; missing access never fails the guide."""
    try:
        return arxiv.fetch_openreview(paper, query)
    except Exception:
        logger.warning("Could not fetch OpenReview discussion for %r", paper.get("title"),
                       exc_info=True)
        return None


def _save_sources(sid: str, row_index: int, paper: dict, discussion: dict | None) -> None:
    """Keep the raw sources next to the guide: full text, LaTeX, versions, reviews."""
    text = _source_text(paper)
    if text:
        storage.save_source_file(sid, row_index, "text.txt", text)
    if paper.get("latex_source"):
        storage.save_source_file(sid, row_index, "source.tex", paper["latex_source"])
    if paper.get("versions"):
        storage.save_source_file(sid, row_index, "versions.json", paper["versions"])
    if discussion:
        storage.save_source_file(sid, row_index, "openreview.json", discussion)


def _source_from_paper(paper: dict, discussion: dict | None = None) -> dict:
    return {
        "arxiv_id": paper["arxiv_id"],
        "url": paper["url"],
        "pdf_url": paper["pdf_url"],
        "title": paper["title"],
        "authors": paper["authors"],
        "published": paper["published"],
        "categories": paper["categories"],
        "abstract": paper["abstract"],
        "paper_text_chars": len(paper["paper_text"]),
        "paper_text_truncated": paper["paper_text_truncated"],
        "source_kind": paper.get("source_kind") or "pdf",
        "versions": (paper.get("versions") or {}).get("versions") or [],
        "openreview": _openreview_summary(discussion),
    }


def _start_preparation_thread(sid: str, row_index: int, query: str, row: dict,
                              run_id: str) -> None:
    threading.Thread(target=_run_preparation, args=(sid, row_index, query, row, run_id),
                     daemon=True).start()


def _saved_source(sid: str, row_index: int, state: dict) -> dict:
    return state.get("source") or (storage.load_preparation(sid, row_index) or {}).get("source") or {}


def _saved_paper(sid: str, row_index: int, state: dict) -> dict:
    """The paper dict a guide was generated from, rebuilt from its saved source summary,
    paper text and raw sources."""
    paper_text = storage.load_paper_text(sid, row_index)
    if not paper_text:
        raise ValueError("The paper text for this guide was not saved. "
                         "Regenerate the guide first.")
    source = _saved_source(sid, row_index, state)
    paper = {key: source.get(key) for key in
             ("arxiv_id", "url", "pdf_url", "title", "abstract")}
    paper.update({key: source.get(key) or [] for key in ("authors", "categories")})
    paper["published"] = source.get("published") or ""
    paper["paper_text"] = paper_text
    paper["source_text"] = storage.load_source_file(sid, row_index, "text.txt") or paper_text
    versions = storage.load_source_file(sid, row_index, "versions.json")
    if versions:
        paper["versions"] = versions
    return paper


def _refetch_paper(sid: str, row_index: int, state: dict) -> None:
    """Fetch the paper text again from the saved source (no LLM call), for guides made
    before the text was saved, and keep it with the raw sources."""
    source = _saved_source(sid, row_index, state)
    link = source.get("pdf_url") or source.get("url") or ""
    if not (source.get("arxiv_id") or link):
        raise ValueError("The paper text for this guide was not saved and its source is "
                         "unknown. Regenerate the guide.")
    paper = arxiv.extract_paper({
        "arxiv_id": source.get("arxiv_id") or "",
        "url": source.get("url") or link,
        "pdf_url": link,
        "title": source.get("title") or "",
        "abstract": source.get("abstract") or "",
        "authors": source.get("authors") or [],
        "published": source.get("published") or "",
        "categories": source.get("categories") or [],
    })
    if not paper.get("paper_text"):
        raise ValueError("Could not read the paper text again. Regenerate the guide.")
    storage.save_paper_text(sid, row_index, paper["paper_text"])
    _save_sources(sid, row_index, paper, None)


def _materialize_sections(sid: str, row_index: int) -> None:
    """Guides saved as a final record only get their sections written out as files
    (in order), so a part can add or replace one without losing the rest."""
    with sm.lock_for(sid, row_index):
        if storage.load_indexed_sections(sid, row_index):
            return
        record = storage.load_preparation(sid, row_index) or {}
        for idx, section in enumerate(record.get("sections") or []):
            storage.save_section(sid, row_index, idx, section)


def _ensure_inputs(sid: str, row_index: int, state: dict,
                   need_discussion: bool = False) -> tuple[dict, dict | None]:
    """The paper, and optionally its OpenReview discussion, for an on-request part.

    Saved inputs are reused; missing ones are rebuilt (paper text re-fetched from the
    saved source, the discussion fetched once). Single-flight per guide, so parts
    started together never fetch twice."""
    with sm.inputs_lock_for(sid, row_index):
        if storage.load_paper_text(sid, row_index) is None:
            _refetch_paper(sid, row_index, state)
        paper = _saved_paper(sid, row_index, state)
        discussion = None
        if need_discussion:
            discussion = storage.load_source_file(sid, row_index, "openreview.json")
            if discussion is None:
                discussion = _fetch_discussion(paper, state.get("arxiv_query") or "")
                if discussion:
                    storage.save_source_file(sid, row_index, "openreview.json", discussion)
    return paper, discussion


# --- saving generated sections (shared by the main run and on-request parts) -----

def _record_section(sid: str, row_index: int, idx: int, section: dict, ai_count: int,
                    touch=None) -> None:
    """Save one AI section and set its ``section_done`` flag together under the
    per-guide lock, so a reader never sees one without the other. ``touch(state)`` may
    update bookkeeping (tokens, duration) in the same write."""
    with sm.lock_for(sid, row_index):
        state = storage.load_generation_state(sid, row_index) or sm.new_preparation_state("")
        storage.save_section(sid, row_index, idx, section)
        done = sm.normalize_section_done(state, ai_count + len(llm.FIXED_SECTION_TITLES))
        done[idx] = True
        state["completed_requests"] = sm.completed_requests(done, ai_count)
        state["total_requests"] = state.get("total_requests") or sm.total_requests(ai_count)
        if touch is not None:
            touch(state)
        storage.save_generation_state(sid, row_index, state)


def _record_closing(sid: str, row_index: int, sections: list[dict], short_briefing: str,
                    prerequisites: str, ai_count: int, touch=None) -> None:
    """Save the two fixed sections and the executive briefing in one locked write."""
    with sm.lock_for(sid, row_index):
        state = storage.load_generation_state(sid, row_index) or sm.new_preparation_state("")
        for offset, section in enumerate(sections):
            storage.save_section(sid, row_index, ai_count + offset, section)
        section_count = ai_count + len(llm.FIXED_SECTION_TITLES)
        done = sm.normalize_section_done(state, section_count)
        for i in range(ai_count, section_count):
            done[i] = True
        state["short_briefing"] = short_briefing
        state["prerequisites"] = prerequisites
        state["completed_requests"] = sm.completed_requests(done, ai_count)
        state["total_requests"] = state.get("total_requests") or sm.total_requests(ai_count)
        if touch is not None:
            touch(state)
        storage.save_generation_state(sid, row_index, state)


def _closing_sections(closing: dict, part_key: str = "closing") -> list[dict]:
    by = llm.made_by(part_key, "closing")
    return [
        {"title": llm.FIXED_SECTION_TITLES[0], "content": closing["questions"], "made_by": by},
        {"title": llm.FIXED_SECTION_TITLES[1], "content": closing["take_away"], "made_by": by},
    ]


def _final_record(sid: str, row_index: int, state: dict, tokens: dict,
                  duration: float) -> dict:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": _saved_source(sid, row_index, state),
        "short_briefing": state.get("short_briefing", ""),
        "prerequisites": state.get("prerequisites", ""),
        "sections": storage.load_sections(sid, row_index),
        "tokens": dict(tokens),
        "duration_seconds": duration,
    }


def _finish_if_whole(sid: str, row_index: int) -> bool:
    """After a part filled a gap: refresh the final record if the guide has one;
    otherwise write it and mark the guide complete once every section and the closing
    exist. Never while a generation worker owns the guide (that worker finishes it).
    Returns whether the guide became complete."""
    if sm.run_active(sid, row_index):
        return False
    with sm.lock_for(sid, row_index):
        state = storage.load_generation_state(sid, row_index)
        if not state:
            return False
        record = storage.load_preparation(sid, row_index)
        if record is not None:
            record["sections"] = storage.load_sections(sid, row_index)
            for key in ("short_briefing", "prerequisites"):
                if state.get(key):
                    record[key] = state[key]
            storage.save_preparation(sid, row_index, record)
            return False
        ai_count = len(state.get("section_titles") or [])
        saved = storage.load_indexed_sections(sid, row_index)
        if not ai_count or not state.get("short_briefing") or not all(
                i in saved for i in range(ai_count + len(llm.FIXED_SECTION_TITLES))):
            return False
        storage.save_preparation(sid, row_index, _final_record(
            sid, row_index, state, state.get("tokens") or {},
            state.get("duration_seconds") or 0))
        state.pop("error", None)
        storage.save_generation_state(sid, row_index, sm.mark_complete(state))
        return True


# --- on-request parts (app.parts): one maker per kind -----------------------------

def _make_section(sid: str, row_index: int, part: parts.Part, state: dict,
                  tokens: dict) -> None:
    titles = parts.Snapshot.load(sid, row_index).ai_titles
    paper, _ = _ensure_inputs(sid, row_index, state)
    title = titles[part.index]
    others = [t for t in titles + list(llm.FIXED_SECTION_TITLES) if t != title]
    content = llm.generate_preparation_section_content(paper, title, others)
    _record_section(sid, row_index, part.index,
                    {"title": title, "content": content,
                     "made_by": llm.made_by(part.key, "section")}, len(titles))
    _finish_if_whole(sid, row_index)


def _make_closing(sid: str, row_index: int, part: parts.Part, state: dict,
                  tokens: dict) -> None:
    titles = parts.Snapshot.load(sid, row_index).ai_titles
    paper, _ = _ensure_inputs(sid, row_index, state)
    closing = llm.generate_preparation_closing(paper, titles)
    _record_closing(sid, row_index, _closing_sections(closing, part.key),
                    closing["short_briefing"], closing["prerequisites"], len(titles))
    _finish_if_whole(sid, row_index)


def _make_plain_questions(sid: str, row_index: int, part: parts.Part, state: dict,
                          tokens: dict) -> None:
    """Plain-language questions alone. On a guide whose questions section holds the
    older structured questions, those move to the critical questions first, so
    nothing is lost or generated twice."""
    titles = parts.Snapshot.load(sid, row_index).ai_titles
    paper, _ = _ensure_inputs(sid, row_index, state)
    plain = llm.generate_plain_questions(paper, titles + [llm.FIXED_SECTION_TITLES[1]])
    questions_title = llm.FIXED_SECTION_TITLES[0]
    with sm.lock_for(sid, row_index):
        saved = storage.load_indexed_sections(sid, row_index)
        idx, section = next(((i, s) for i, s in saved.items()
                             if s.get("title") == questions_title),
                            (len(titles), None))
        critical = storage.load_critical(sid, row_index) or {}
        if parts.questions_kind(section) == "structured" and critical.get("status") != "complete":
            record = storage.load_preparation(sid, row_index) or {}
            current = storage.load_generation_state(sid, row_index) or {}
            discussion = storage.load_source_file(sid, row_index, "openreview.json")
            storage.save_critical(sid, row_index, {
                "status": sm.PartStatus.COMPLETE.value,
                "generated_at": record.get("generated_at")
                or datetime.now(timezone.utc).isoformat(),
                "items": section["questions"],
                "verification": record.get("quote_verification")
                or current.get("quote_verification") or {},
                "has_rebuttals": llm.has_rebuttals(discussion),
                "made_by": {"part": "critical", "migrated_from": "questions-section"},
            })
        storage.save_section(sid, row_index, idx, {
            "title": questions_title, "content": plain,
            "made_by": llm.made_by(part.key, "plain-questions")})
    _finish_if_whole(sid, row_index)


def _make_critical(sid: str, row_index: int, part: parts.Part, state: dict,
                   tokens: dict) -> None:
    """Claim-targeted questions that go past any OpenReview rebuttal: reuse (or build)
    the claim–evidence map, verify quotes and save ``<row>.critical.json``."""
    started = time.monotonic()
    paper, discussion = _ensure_inputs(sid, row_index, state, need_discussion=True)
    source_text = _source_text(paper)
    claims_record = storage.load_claims(sid, row_index)
    if not (claims_record or {}).get("claims"):
        claims = llm.generate_claim_map(paper)
        claims_verification = questions.verify_claims(claims, questions.SourceIndex(source_text))
        claims_record = {"claims": claims, "verification": claims_verification}
        with sm.lock_for(sid, row_index):
            storage.save_claims(sid, row_index, claims_record)
    claims = claims_record["claims"]
    rebuttals = llm.has_rebuttals(discussion)
    raw = llm.generate_critical_questions(paper, claims, discussion)
    finished = questions.finalize(raw, claims, source_text, rebuttals)
    with sm.lock_for(sid, row_index):
        storage.save_critical(sid, row_index, {
            "status": sm.PartStatus.COMPLETE.value,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "items": finished["items"],
            "verification": {**finished["verification"],
                             **(claims_record.get("verification") or {})},
            "has_rebuttals": rebuttals,
            "made_by": llm.made_by(part.key, "critical"),
            "tokens": dict(tokens),
            "duration_seconds": time.monotonic() - started,
        })


_PART_MAKERS = {
    "section": _make_section,
    "closing": _make_closing,
    "plain-questions": _make_plain_questions,
    "critical": _make_critical,
}


def _add_tokens(sid: str, row_index: int, tokens: dict) -> None:
    """Count a part's AI usage in the guide's totals (state and final record)."""
    if not any(tokens.values()):
        return
    with sm.lock_for(sid, row_index):
        for load, save in ((storage.load_generation_state, storage.save_generation_state),
                           (storage.load_preparation, storage.save_preparation)):
            target = load(sid, row_index)
            if target is None:
                continue
            totals = dict(target.get("tokens") or {})
            for key, value in tokens.items():
                totals[key] = totals.get(key, 0) + value
            target["tokens"] = totals
            save(sid, row_index, target)


def _run_part(sid: str, row_index: int, key: str, run_id: str) -> None:
    """Background job for one on-request part (see ``sm.begin_part``)."""
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cached_tokens": 0}
    tokens_lock = threading.Lock()

    def _on_usage(usage):
        with tokens_lock:
            for token_key in tokens:
                tokens[token_key] += usage.get(token_key, 0)

    llm.set_usage_callback(_on_usage)
    try:
        part = parts.find(parts.Snapshot.load(sid, row_index), key)
        if part is not None:
            _materialize_sections(sid, row_index)
            state = storage.load_generation_state(sid, row_index) or {}
            _PART_MAKERS[part.kind](sid, row_index, part, state, tokens)
        if key != "critical" or part is None:
            with sm.lock_for(sid, row_index):
                storage.clear_job(sid, row_index, key)
    except Exception as e:
        logger.exception("generating part %s failed for %s/%s", key, sid, row_index)
        with sm.lock_for(sid, row_index):
            storage.save_job(sid, row_index, key, {
                "status": sm.PartStatus.ERROR.value,
                "error": str(e) or "This part could not be generated. Try again.",
                "tokens": dict(tokens)})
    finally:
        llm.clear_usage_callback()
        _add_tokens(sid, row_index, tokens)
        sm.finish_part(sid, row_index, key, run_id)


def _start_part_thread(sid: str, row_index: int, key: str, run_id: str) -> None:
    threading.Thread(target=_run_part, args=(sid, row_index, key, run_id),
                     daemon=True).start()


def _generate_one_section(sid: str, row_index: int, paper: dict, section: dict,
                          idx: int, usage_callback, save_section) -> None:
    """Generate one AI preparation section in a worker thread.

    The section file and its ``section_done`` flag are written together by
    ``save_section`` under the per-guide lock, so a reader never sees a saved section
    without its flag (or a flag without its section)."""
    title = section["title"]
    state_lock = sm.lock_for(sid, row_index)
    try:
        llm.set_usage_callback(usage_callback)
        with state_lock:
            current = storage.load_generation_state(sid, row_index)
        if sm.status_of(current) is sm.GenerationStatus.PAUSED:
            return
        content = llm.generate_preparation_section_content(paper, title, section.get("other_titles"))
        save_section(idx, {"title": title, "content": content,
                           "made_by": llm.made_by(f"section-{idx}", "section")})
    finally:
        llm.clear_usage_callback()


def _generate_closing(sid: str, row_index: int, paper: dict, section_titles: list[str],
                      usage_callback, save_closing) -> None:
    """Generate the fixed sections (plain-language questions and the key take-away)
    and the executive briefing with a single request."""
    state_lock = sm.lock_for(sid, row_index)
    try:
        llm.set_usage_callback(usage_callback)
        with state_lock:
            current = storage.load_generation_state(sid, row_index)
        if sm.status_of(current) is sm.GenerationStatus.PAUSED:
            return
        closing = llm.generate_preparation_closing(paper, section_titles)
        save_closing(_closing_sections(closing), closing["short_briefing"],
                     closing["prerequisites"])
    finally:
        llm.clear_usage_callback()


def rerender_questions(sid: str, row_index: int) -> bool:
    """Re-render a guide's questions section from its saved structured questions and
    claim map, without any LLM call (e.g. after the rendering changes). Returns whether
    anything was rewritten. Refuses while a worker owns the guide."""
    if sm.run_active(sid, row_index):
        raise sm.InvalidTransition("Wait for this guide to finish before re-rendering it.")
    if sm.parts_active(sid, row_index):
        raise sm.InvalidTransition(sm.PARTS_BUSY_MESSAGE)
    with sm.lock_for(sid, row_index):
        state = storage.load_generation_state(sid, row_index) or {}
        index = len(state.get("section_titles") or [])
        sections = storage.load_sections(sid, row_index)
        section = next((s for s in sections if s.get("title") == llm.FIXED_SECTION_TITLES[0]),
                        None)
        if not section or not isinstance(section.get("questions"), list):
            return False
        claims = (storage.load_claims(sid, row_index) or {}).get("claims") or []
        section["content"] = questions.rerender(section["questions"], claims)
        storage.save_section(sid, row_index, index, section)
        record = storage.load_preparation(sid, row_index)
        if record is not None:
            record["sections"] = [section if s.get("title") == section["title"] else s
                                  for s in record.get("sections") or []]
            storage.save_preparation(sid, row_index, record)
        return True


def _run_preparation(sid: str, row_index: int, query: str, row: dict,
                     run_id: str) -> None:
    state_lock = sm.lock_for(sid, row_index)
    started = time.monotonic()
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cached_tokens": 0}
    tokens_lock = threading.Lock()

    def _on_usage(usage):
        with tokens_lock:
            for token_key in tokens:
                tokens[token_key] += usage.get(token_key, 0)

    llm.set_usage_callback(_on_usage)
    try:
        if arxiv.is_article_url(query):
            paper = {
                "arxiv_id": "",
                "url": query,
                "pdf_url": query,
                "title": row["paper"],
                "abstract": "",
                "authors": [],
                "published": "",
                "categories": [],
            }
            paper = arxiv.extract_paper(paper)
            html_meta = paper.get("html_metadata") or {}
            for key in ("title", "authors", "published", "categories"):
                if not paper.get(key) and html_meta.get(key):
                    paper[key] = html_meta[key]
            missing = [key for key in ("title", "authors", "published", "categories")
                       if not paper.get(key)]
            meta = {}
            if missing:
                try:
                    meta = llm.extract_paper_metadata(paper)
                except Exception:
                    logger.warning("Could not extract article metadata; keeping empty fields", exc_info=True)
                    meta = {}
            for key in missing:
                if meta.get(key):
                    paper[key] = meta[key]
            paper["published"] = (paper.get("published") or "")[:10]
        else:
            paper = arxiv.find_paper(query, title=row["paper"], presenter=row["student"])
            if paper is None:
                with state_lock:
                    state = (storage.load_generation_state(sid, row_index)
                             or sm.new_preparation_state(query))
                    state = sm.mark_failed(
                        state,
                        "No confident arXiv match was found. Paste an arXiv URL or ID and try again.")
                    storage.save_generation_state(sid, row_index, state)
                return
            paper = arxiv.extract_paper(paper)

        discussion = _fetch_discussion(paper, query)
        source = _source_from_paper(paper, discussion)
        if paper.get("paper_text"):
            storage.save_paper_text(sid, row_index, paper["paper_text"])
        _save_sources(sid, row_index, paper, discussion)

        state = storage.load_generation_state(sid, row_index)
        if state is None:
            storage.clear_preparation(sid, row_index)
            storage.clear_sections(sid, row_index)
            state = sm.new_preparation_state(query)

        with state_lock:
            state = storage.load_generation_state(sid, row_index) or state
            state["arxiv_query"] = query
            state["source"] = source
            if sm.status_of(state) is sm.GenerationStatus.PAUSED:
                state["status"] = sm.GenerationStatus.PAUSED.value
            else:
                state["status"] = sm.GenerationStatus.RUNNING.value
            if sm.status_of(state) not in (sm.GenerationStatus.RUNNING,
                                           sm.GenerationStatus.PAUSED):
                return
            state["tokens"] = dict(tokens)
            state["duration_seconds"] = time.monotonic() - started
            storage.save_generation_state(sid, row_index, state)

        state = storage.load_generation_state(sid, row_index) or state
        if sm.status_of(state) is sm.GenerationStatus.PAUSED:
            return

        if not state.get("section_titles"):
            sm.set_phase(sid, row_index, sm.GenerationPhase.TITLES)
            section_titles = llm.generate_preparation_section_titles(paper)
            with state_lock:
                persisted = storage.load_generation_state(sid, row_index) \
                    or sm.new_preparation_state(query)
                persisted["status"] = (
                    sm.GenerationStatus.PAUSED.value
                    if sm.status_of(persisted) is sm.GenerationStatus.PAUSED
                    else sm.GenerationStatus.RUNNING.value)
                persisted["section_titles"] = section_titles
                persisted["completed_requests"] = persisted.get("completed_requests", 0) + 1
                storage.save_generation_state(sid, row_index, persisted)
                state = persisted
        else:
            section_titles = state["section_titles"]

        sm.set_phase(sid, row_index, sm.GenerationPhase.SECTIONS)
        with state_lock:
            state = storage.load_generation_state(sid, row_index) or state
            state["total_requests"] = sm.total_requests(len(section_titles))
            if sm.status_of(state) is not sm.GenerationStatus.PAUSED:
                state["status"] = sm.GenerationStatus.RUNNING.value
            state["tokens"] = dict(tokens)
            state["duration_seconds"] = time.monotonic() - started
            storage.save_generation_state(sid, row_index, state)
        if sm.status_of(state) is sm.GenerationStatus.PAUSED:
            return

        ai_count = len(section_titles)
        section_count = ai_count + len(llm.FIXED_SECTION_TITLES)
        all_titles = section_titles + list(llm.FIXED_SECTION_TITLES)

        with state_lock:
            state = storage.load_generation_state(sid, row_index) or state
            sm.normalize_section_done(state, section_count)
            state["tokens"] = dict(tokens)
            state["duration_seconds"] = time.monotonic() - started
            storage.save_generation_state(sid, row_index, state)

        def _touch(state):
            with tokens_lock:
                state["tokens"] = dict(tokens)
            state["duration_seconds"] = time.monotonic() - started

        def _save_section(idx, section):
            _record_section(sid, row_index, idx, section, ai_count, _touch)

        def _save_closing(sections, short_briefing, prerequisites):
            _record_closing(sid, row_index, sections, short_briefing, prerequisites,
                            ai_count, _touch)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = []
            for idx, title in enumerate(section_titles):
                if state["section_done"][idx]:
                    continue
                section = {"title": title,
                           "other_titles": [t for t in all_titles if t != title]}
                futures.append(pool.submit(_generate_one_section, sid, row_index, paper, section,
                                           idx, _on_usage, _save_section))
            if not (all(state["section_done"][ai_count:]) and state.get("short_briefing")):
                futures.append(pool.submit(_generate_closing, sid, row_index, paper, section_titles,
                                           _on_usage, _save_closing))
            for future in futures:
                future.result()

        sm.set_phase(sid, row_index, sm.GenerationPhase.FINISHING)
        state = storage.load_generation_state(sid, row_index) or state
        if sm.status_of(state) is sm.GenerationStatus.PAUSED:
            return

        storage.save_preparation(sid, row_index, _final_record(
            sid, row_index, state, tokens, time.monotonic() - started))
        with state_lock:
            state = storage.load_generation_state(sid, row_index) or state
            state["tokens"] = dict(tokens)
            state["duration_seconds"] = time.monotonic() - started
            # A pause that landed between the unlocked check and this write must win:
            # finishing the work must not overwrite the user's pause.
            if sm.status_of(state) is sm.GenerationStatus.PAUSED:
                storage.save_generation_state(sid, row_index, state)
                return
            state = sm.mark_complete(state)
            storage.save_generation_state(sid, row_index, state)
    except Exception as e:
        logger.exception("preparation generation failed for %s/%s", sid, row_index)
        with state_lock:
            state = (storage.load_generation_state(sid, row_index)
                     or sm.new_preparation_state(query))
            state = sm.mark_failed(state, str(e))
            state["tokens"] = dict(tokens)
            state["duration_seconds"] = time.monotonic() - started
            storage.save_generation_state(sid, row_index, state)
    finally:
        llm.clear_usage_callback()
        sm.finish_run(sid, row_index, run_id)


async def _prepare_start(request: Request, sid: str, row_index: int,
                         arxiv_query: str) -> Response:
    _, row, error = await _load_prepare_row(sid, row_index)
    if error is not None:
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=404,
            context={"message": error})
    query = arxiv_query.strip() or (row.get("paper_url") or "").strip() or row["paper"]
    sm.reconcile(sid, row_index)
    try:
        run_id = sm.begin_generation(sid, row_index, query)
    except sm.InvalidTransition as exc:
        return await _prepare_response(request, sid, row_index, status_code=409,
                                       error=str(exc))
    if run_id is None:
        return await _prepare_response(
            request, sid, row_index, status_code=409,
            error="This guide is already generating. Wait for it to finish.")
    _start_preparation_thread(sid, row_index, query, row, run_id)
    return RedirectResponse(f"/prepare/{sid}/{row_index}", status_code=303)


def _summary_context(preparation: dict, critical: dict | None = None,
                     claims: list[dict] | None = None) -> str:
    parts = []
    briefing = (preparation.get("short_briefing") or "").strip()
    if briefing:
        parts.append("### Executive briefing\n\n" + briefing)
    prerequisites = (preparation.get("prerequisites") or "").strip()
    if prerequisites:
        parts.append("### Prerequisites\n\n" + prerequisites)
    for section in preparation.get("sections") or []:
        content = (section.get("content") or "").strip()
        if not content:
            continue
        parts.append(f"### {section.get('title') or 'Section'}\n\n{content}")
    if (critical or {}).get("status") == sm.PartStatus.COMPLETE.value \
            and critical.get("items"):
        parts.append("### Critical questions\n\n" + questions.rerender(critical["items"],
                                                                       claims or []))
    return "\n\n".join(parts)


def _build_chat_context(sid: str, row_index: int, preparation: dict | None,
                        use_paper: bool, use_summary: bool,
                        link_urls: list[str], links: list[dict]) -> str:
    parts = []
    if use_paper:
        text = storage.load_paper_text(sid, row_index)
        if text is None:
            raise _ChatContextError(
                "The paper text for this guide was not saved. Regenerate the preparation "
                "guide to chat with the paper.")
        parts.append("## Paper text\n\n" + text)
        if (preparation or {}).get("source", {}).get("paper_text_truncated"):
            parts.append("(The paper text was truncated before analysis.)")
    if use_summary and preparation is not None:
        summary = _summary_context(
            preparation, storage.load_critical(sid, row_index),
            (storage.load_claims(sid, row_index) or {}).get("claims"))
        if summary:
            parts.append("## Generated preparation summary\n\n" + summary)
    for link in links:
        url = link.get("url", "")
        if url not in link_urls:
            continue
        parts.append(f"## Source: {url}\n\n{link.get('text') or ''}")
        if link.get("truncated"):
            parts.append("(Only the beginning of this source is included.)")
    if not parts:
        raise _ChatContextError("Select at least one context source.")
    return "\n\n".join(parts)


async def _prepare_response(request: Request, sid: str, row_index: int,
                             status_code: int = 200,
                             error: str | None = None) -> Response:
    rows, row, load_error = await _load_prepare_row(sid, row_index)
    if load_error is not None:
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=404,
            context={"message": load_error})
    view = sm.prepare_view(sid, row_index)
    return templates.TemplateResponse(request=request, name="prepare.html",
                                      status_code=status_code,
                                      context={**view, "request": request,
                                               "sid": sid, "row": row,
                                               "row_index": row_index,
                                               "error": error})


@app.get("/prepare/{sid}/{row_index}")
async def prepare(request: Request, sid: str, row_index: int):
    return await _prepare_response(request, sid, row_index)


@app.get("/prepare/{sid}/{row_index}/status")
async def prepare_status(sid: str, row_index: int):
    _, _, error = await _load_prepare_row(sid, row_index)
    if error is not None:
        return JSONResponse({"error": error}, status_code=404)
    return sm.status_payload(sid, row_index)


@app.post("/prepare/{sid}/{row_index}/generate")
async def prepare_generate(request: Request, sid: str, row_index: int,
                           arxiv_query: str = Form("")):
    return await _prepare_start(request, sid, row_index, arxiv_query)


@app.post("/prepare/{sid}/{row_index}/regenerate")
async def prepare_regenerate(request: Request, sid: str, row_index: int,
                             arxiv_query: str = Form("")):
    return await _prepare_start(request, sid, row_index, arxiv_query)


@app.post("/prepare/{sid}/{row_index}/clear")
async def prepare_clear(request: Request, sid: str, row_index: int):
    _, row, error = await _load_prepare_row(sid, row_index)
    if error is not None:
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=404,
            context={"message": error})
    try:
        sm.clear(sid, row_index)
    except sm.InvalidTransition as exc:
        return await _prepare_response(request, sid, row_index, status_code=409,
                                       error=str(exc))
    return RedirectResponse(f"/prepare/{sid}/{row_index}", status_code=303)


@app.post("/prepare/{sid}/{row_index}/parts/{key}")
async def prepare_part(request: Request, sid: str, row_index: int, key: str):
    """Generate one missing part of the guide (see ``app.parts``)."""
    _, row, error = await _load_prepare_row(sid, row_index)
    if error is None and not parts.is_known_key(key):
        error = "That part of the guide does not exist."
    if error is not None:
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=404,
            context={"message": error})
    sm.reconcile(sid, row_index)
    try:
        run_id, part = sm.begin_part(sid, row_index, key)
    except sm.InvalidTransition as exc:
        return await _prepare_response(request, sid, row_index, status_code=409,
                                       error=str(exc))
    _start_part_thread(sid, row_index, key, run_id)
    return RedirectResponse(f"/prepare/{sid}/{row_index}#{part.anchor}", status_code=303)


@app.post("/prepare/{sid}/{row_index}/pause")
async def prepare_pause(request: Request, sid: str, row_index: int):
    _, row, error = await _load_prepare_row(sid, row_index)
    if error is not None:
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=404,
            context={"message": error})
    try:
        sm.pause(sid, row_index)
    except sm.InvalidTransition as exc:
        return await _prepare_response(request, sid, row_index, status_code=409,
                                       error=str(exc))
    return RedirectResponse(f"/prepare/{sid}/{row_index}", status_code=303)


@app.post("/prepare/{sid}/{row_index}/resume")
async def prepare_resume(request: Request, sid: str, row_index: int):
    _, row, error = await _load_prepare_row(sid, row_index)
    if error is not None:
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=404,
            context={"message": error})
    try:
        state = sm.resume(sid, row_index)
    except sm.InvalidTransition as exc:
        return await _prepare_response(request, sid, row_index, status_code=409,
                                       error=str(exc))
    run_id = sm.claim_run(sid, row_index)
    if run_id is None:
        return await _prepare_response(
            request, sid, row_index, status_code=409,
            error="This guide is already generating. Wait for it to finish.")
    query = state.get("arxiv_query") or row["paper"]
    _start_preparation_thread(sid, row_index, query, row, run_id)
    return RedirectResponse(f"/prepare/{sid}/{row_index}", status_code=303)


@app.get("/prepare/{sid}/{row_index}/chat")
async def chat_get(sid: str, row_index: int):
    _, _, error = await _load_prepare_row(sid, row_index)
    if error is not None:
        return JSONResponse({"error": error}, status_code=404)
    view = sm.prepare_view(sid, row_index)
    preparation = view["preparation"]
    chat = storage.load_chat(sid, row_index)
    return {
        "messages": _chat_messages_json(chat["messages"]),
        "links": _chat_links_json(chat["links"]),
        "paper_available": storage.load_paper_text(sid, row_index) is not None,
        "summary_available": preparation is not None and bool(_summary_context(preparation)),
    }


@app.post("/prepare/{sid}/{row_index}/chat")
async def chat_post(request: Request, sid: str, row_index: int):
    _, _, error = await _load_prepare_row(sid, row_index)
    if error is not None:
        return JSONResponse({"error": error}, status_code=404)

    form = await request.form()
    message = str(form.get("message") or "").strip()
    use_paper = form.get("use_paper") == "on"
    use_summary = form.get("use_summary") == "on"
    link_urls = [str(value) for value in form.getlist("links")]

    if not message:
        return JSONResponse({"error": "Type a question first."}, status_code=422)
    if len(message) > MAX_CHAT_MESSAGE_CHARS:
        return JSONResponse({"error": "That question is too long (4,000 characters max)."},
                            status_code=422)

    lock = sm.chat_lock_for(sid, row_index)
    with lock:
        stored_links = list(storage.load_chat(sid, row_index)["links"])
    preparation = sm.prepare_view(sid, row_index)["preparation"]
    try:
        context = _build_chat_context(sid, row_index, preparation,
                                      use_paper, use_summary, link_urls, stored_links)
    except _ChatContextError as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)

    with lock:
        chat = storage.load_chat(sid, row_index)
        chat["messages"].append({"role": "user", "content": message})
        storage.save_chat(sid, row_index, chat)
        history = list(chat["messages"])

    try:
        reply = await run_in_threadpool(llm.answer_question, context, history)
    except Exception as exc:
        logger.exception("chat request failed for %s/%s", sid, row_index)
        with lock:
            chat = storage.load_chat(sid, row_index)
            for position in range(len(chat["messages"]) - 1, -1, -1):
                if (chat["messages"][position].get("role") == "user"
                        and chat["messages"][position].get("content") == message):
                    del chat["messages"][position]
                    break
            storage.save_chat(sid, row_index, chat)
        return JSONResponse({"error": llm.describe_error(exc)}, status_code=502)

    with lock:
        chat = storage.load_chat(sid, row_index)
        chat["messages"].append({"role": "assistant", "content": reply})
        storage.save_chat(sid, row_index, chat)
        messages = list(chat["messages"])
    return {"messages": _chat_messages_json(messages)}


@app.post("/prepare/{sid}/{row_index}/chat/links")
async def chat_link_add(request: Request, sid: str, row_index: int):
    _, _, error = await _load_prepare_row(sid, row_index)
    if error is not None:
        return JSONResponse({"error": error}, status_code=404)

    form = await request.form()
    url = str(form.get("url") or "").strip()
    if not re.match(r"^https?://", url, re.IGNORECASE):
        return JSONResponse({"error": "Enter a full http(s) link."}, status_code=422)

    lock = sm.chat_lock_for(sid, row_index)
    with lock:
        links = storage.load_chat(sid, row_index)["links"]
        if any(link.get("url") == url for link in links):
            return JSONResponse({"error": "This link is already added."}, status_code=409)
        if len(links) >= MAX_CHAT_LINKS:
            return JSONResponse({"error": f"You can add at most {MAX_CHAT_LINKS} links."},
                                status_code=409)

    stub = {"arxiv_id": "", "url": url, "pdf_url": url, "title": "", "abstract": "",
            "authors": [], "published": "", "categories": []}
    try:
        paper = await run_in_threadpool(arxiv.extract_paper, stub)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    text = paper.get("paper_text") or ""

    with lock:
        chat = storage.load_chat(sid, row_index)
        # Re-check both limits: the fetch above is slow, so another request may have
        # added links in the meantime.
        if any(link.get("url") == url for link in chat["links"]):
            return JSONResponse({"error": "This link is already added."}, status_code=409)
        if len(chat["links"]) >= MAX_CHAT_LINKS:
            return JSONResponse({"error": f"You can add at most {MAX_CHAT_LINKS} links."},
                                status_code=409)
        chat["links"].append({"url": url, "title": urlparse(url).netloc or url,
                              "text": text[:LINK_TEXT_LIMIT],
                              "truncated": len(text) > LINK_TEXT_LIMIT})
        storage.save_chat(sid, row_index, chat)
        links = list(chat["links"])
    return {"links": _chat_links_json(links)}


@app.post("/prepare/{sid}/{row_index}/chat/links/remove")
async def chat_link_remove(request: Request, sid: str, row_index: int):
    _, _, error = await _load_prepare_row(sid, row_index)
    if error is not None:
        return JSONResponse({"error": error}, status_code=404)

    form = await request.form()
    url = str(form.get("url") or "").strip()
    lock = sm.chat_lock_for(sid, row_index)
    with lock:
        chat = storage.load_chat(sid, row_index)
        remaining = [link for link in chat["links"] if link.get("url") != url]
        if len(remaining) == len(chat["links"]):
            return JSONResponse({"error": "Link not found."}, status_code=404)
        chat["links"] = remaining
        storage.save_chat(sid, row_index, chat)
    return {"links": _chat_links_json(remaining)}


@app.post("/prepare/{sid}/{row_index}/chat/clear")
async def chat_clear(sid: str, row_index: int):
    _, _, error = await _load_prepare_row(sid, row_index)
    if error is not None:
        return JSONResponse({"error": error}, status_code=404)
    lock = sm.chat_lock_for(sid, row_index)
    with lock:
        chat = storage.load_chat(sid, row_index)
        chat["messages"] = []
        storage.save_chat(sid, row_index, chat)
    return {"messages": []}


def _session_summaries() -> list[dict]:
    """Session metas with stage, talk/guide counts and date range, upcoming first."""
    return sm.session_summaries()


@app.get("/history")
async def history(request: Request):
    return templates.TemplateResponse(request=request, name="history.html",
                                      context={"sessions": _session_summaries()})


def _mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "\u2022" * len(value)
    return f"{value[:3]}\u2026{value[-4:]}"


def _settings_context(request: Request, values: dict | None = None,
                      error: str | None = None) -> dict:
    s = get_settings()
    sources = setting_sources()
    locked = locked_fields()
    effective = {field: getattr(s, field) for field in SETTING_FIELDS}
    for field, value in (values or {}).items():
        if field in SETTING_FIELDS and field not in locked:
            effective[field] = value
    effective["llm_api_key"] = ""
    return {
        "request": request,
        "values": effective,
        "sources": sources,
        "overridden": {field: sources[field] in LOCKED_SOURCES
                       for field in SETTING_FIELDS},
        "api_key_masked": _mask_secret(s.llm_api_key),
        "api_key_saved": bool(load_saved_settings().get("llm_api_key")),
        "error": error,
    }


@app.get("/settings")
async def settings_page(request: Request):
    return templates.TemplateResponse(request=request, name="settings.html",
                                      context=_settings_context(request))


@app.post("/settings")
async def settings_save(request: Request):
    form = await request.form()
    locked = locked_fields()
    updates = {}
    submitted = {}
    error = None

    if "llm_base_url" not in locked:
        base_url = str(form.get("llm_base_url", "")).strip()
        submitted["llm_base_url"] = base_url
        if not base_url.startswith(("http://", "https://")):
            error = "Base URL must start with http:// or https://."
        else:
            updates["llm_base_url"] = base_url

    if "llm_model" not in locked:
        model = str(form.get("llm_model", "")).strip()
        submitted["llm_model"] = model
        if not error and not model:
            error = "Model is required."
        elif not error:
            updates["llm_model"] = model

    if "arxiv_timeout_seconds" not in locked:
        raw_timeout = str(form.get("arxiv_timeout_seconds", "")).strip()
        submitted["arxiv_timeout_seconds"] = raw_timeout
        if not error:
            try:
                timeout = int(raw_timeout)
            except ValueError:
                error = "arXiv timeout must be a whole number between 1 and 3600."
            else:
                if 1 <= timeout <= 3600:
                    updates["arxiv_timeout_seconds"] = timeout
                else:
                    error = "arXiv timeout must be a whole number between 1 and 3600."

    remove = ()
    if "llm_api_key" not in locked:
        api_key = str(form.get("llm_api_key", "")).strip()
        if str(form.get("clear_llm_api_key", "")) == "1":
            remove = ("llm_api_key",)
        elif api_key:
            updates["llm_api_key"] = api_key

    if error:
        return templates.TemplateResponse(
            request=request, name="settings.html", status_code=422,
            context=_settings_context(request, values=submitted, error=error))

    update_saved_settings(updates, remove=remove)
    return RedirectResponse("/settings", status_code=303)


def _resolve_llm_credentials(llm_base_url: str, llm_api_key: str) -> tuple[str, str]:
    """Form values when provided, otherwise the effective saved/env settings."""
    s = get_settings()
    base_url = llm_base_url.strip() or s.llm_base_url
    api_key = llm_api_key.strip() or s.llm_api_key
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("Base URL must start with http:// or https://.")
    if not api_key:
        raise ValueError("API key is required.")
    return base_url, api_key


@app.post("/settings/models")
async def settings_models(llm_base_url: str = Form(""), llm_api_key: str = Form("")):
    try:
        base_url, api_key = _resolve_llm_credentials(llm_base_url, llm_api_key)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=422)
    try:
        models = llm.list_models(base_url, api_key)
    except Exception as e:
        logger.exception("Could not list models from %s", base_url)
        return JSONResponse({"error": llm.describe_error(e)}, status_code=502)
    return {"models": models}


@app.post("/settings/test-connection")
async def settings_test_connection(llm_base_url: str = Form(""), llm_api_key: str = Form("")):
    try:
        base_url, api_key = _resolve_llm_credentials(llm_base_url, llm_api_key)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=422)
    try:
        models = llm.list_models(base_url, api_key)
    except Exception as e:
        logger.warning("Connection test to %s failed", base_url, exc_info=True)
        return JSONResponse({"error": llm.describe_error(e)}, status_code=502)
    if models:
        return {"message": f"Connection successful — {len(models)} models available."}
    return {"message": "Connection successful."}


@app.get("/session/{sid}")
async def session_detail(request: Request, sid: str):
    try:
        view = sm.session_view(sid)
    except FileNotFoundError:
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=404,
            context={"message": f"Session {sid} not found."})
    return templates.TemplateResponse(request=request, name="session.html",
                                      context={**view, "request": request})


async def _edit_form(request: Request, sid: str):
    try:
        meta = storage.get_session(sid)
    except FileNotFoundError:
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=404,
            context={"message": f"Session {sid} not found."})
    return templates.TemplateResponse(request=request, name="edit.html",
                                      context={"sid": sid, "meta": meta})


async def _edit_submit(request: Request, sid: str):
    try:
        meta = storage.get_session(sid)
    except FileNotFoundError:
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=404,
            context={"message": f"Session {sid} not found."})

    form = await request.form()
    venue = form.get("venue", meta.get("venue", ""))
    start_time = form.get("start_time", meta.get("start_time", ""))
    end_time = form.get("end_time", meta.get("end_time", ""))
    course_title = form.get("course_title", meta.get("course_title", ""))

    venue = (venue or "").strip() if isinstance(venue, str) else venue
    course_title = (course_title or "").strip() if isinstance(course_title, str) else course_title

    storage.update_session_meta(sid, venue=venue, start_time=start_time,
                                end_time=end_time, course_title=course_title)

    if storage.has_selection(sid):
        selected = storage.load_selection(sid)
        ics_text = build_calendar(selected, venue=venue, start_time=start_time,
                                  end_time=end_time, course_title=course_title)
        storage.save_ics(sid, ics_text)

    return RedirectResponse(f"/session/{sid}", status_code=303)


@app.get("/edit/{sid}")
@app.get("/session/{sid}/edit")
@app.get("/sessions/{sid}/edit")
@app.get("/confirm/{sid}/edit")
async def edit_form(request: Request, sid: str):
    return await _edit_form(request, sid)


@app.post("/edit/{sid}")
@app.post("/session/{sid}/edit")
@app.post("/sessions/{sid}/edit")
@app.post("/confirm/{sid}/edit")
async def edit_submit(request: Request, sid: str):
    return await _edit_submit(request, sid)


@app.post("/delete/{sid}")
async def delete_session(request: Request, sid: str):
    try:
        storage.delete_session(sid)
    except FileNotFoundError:
        return templates.TemplateResponse(
            request=request, name="error.html", status_code=404,
            context={"message": f"Session {sid} not found."})
    sm.forget_session(sid)
    return RedirectResponse("/history", status_code=303)
