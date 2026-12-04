"""The parts of a preparation guide that can be generated one at a time.

A guide is a set of saved outputs, each made from inputs by one step::

    source (arXiv id / PDF url) → paper text → section titles → sections + closing
    paper text → claim map → critical questions

This module is the step table: which parts exist, which are missing (decided from the
saved files only) and how many AI requests each costs. It makes no LLM or network
calls. ``app.state`` owns the job lifecycle and ``app.main`` the step that makes each
kind of part (``main._PART_MAKERS``).

Adding a part: add a ``Part`` in :func:`missing_parts`, a maker in
``main._PART_MAKERS`` for its ``kind``, and a ``part_action`` placeholder in
``templates/prepare.html``.

Run ``python -m app.parts --report`` for a dry-run listing of what every saved guide
is missing and what generating it would cost.
"""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from app import llm, storage

SECTION_KEY_RE = re.compile(r"^section-(\d{1,3})$")
KINDS = ("section", "closing", "plain-questions", "critical")


@dataclass(frozen=True)
class Part:
    key: str
    kind: str
    label: str
    slot: str
    anchor: str
    requests: int
    index: int | None = None

    @property
    def button(self) -> str:
        return f"Generate {self.label}"


def is_known_key(key: str) -> bool:
    return key in KINDS[1:] or bool(SECTION_KEY_RE.match(key))


def questions_kind(section: dict | None) -> str | None:
    """``plain`` (Markdown list), ``structured`` (critical-style questions saved inside
    the questions section by guides made before they became optional), ``empty`` or
    ``None`` when there is no questions section."""
    if section is None:
        return None
    items = section.get("questions")
    if isinstance(items, list) and items and "made_by" not in section:
        return "structured"
    content = section.get("content")
    if isinstance(content, str) and content.strip():
        return "plain"
    return "empty"


@dataclass
class Snapshot:
    """What is saved for one guide, read from disk."""
    sid: str
    row_index: int
    state: dict
    sections: dict[int, dict]
    record: dict | None
    critical: dict | None
    has_paper_text: bool
    has_claims: bool

    @classmethod
    def load(cls, sid: str, row_index: int) -> "Snapshot":
        record = storage.load_preparation(sid, row_index)
        sections = storage.load_indexed_sections(sid, row_index)
        if not sections and record:
            # Guides saved as a final record only: its sections, in order.
            sections = dict(enumerate(record.get("sections") or []))
        return cls(
            sid=sid, row_index=row_index,
            state=storage.load_generation_state(sid, row_index) or {},
            sections=sections,
            record=record,
            critical=storage.load_critical(sid, row_index),
            has_paper_text=storage.load_paper_text(sid, row_index) is not None,
            has_claims=bool((storage.load_claims(sid, row_index) or {}).get("claims")),
        )

    @property
    def by_title(self) -> dict[str, dict]:
        return {s.get("title"): s for s in self.sections.values()}

    @property
    def ai_titles(self) -> list[str]:
        titles = list(self.state.get("section_titles") or [])
        if titles:
            return titles
        return [s.get("title") for _, s in sorted(self.sections.items())
                if s.get("title") not in llm.FIXED_SECTION_TITLES]

    @property
    def briefing(self) -> str:
        return (self.state.get("short_briefing")
                or (self.record or {}).get("short_briefing") or "")

    @property
    def source(self) -> dict:
        return self.state.get("source") or (self.record or {}).get("source") or {}

    @property
    def inputs_rebuildable(self) -> bool:
        """The paper text is saved, or can be fetched again from the saved source."""
        source = self.source
        return self.has_paper_text or bool(
            source.get("arxiv_id") or source.get("pdf_url") or source.get("url"))


def missing_parts(snap: Snapshot) -> list[Part]:
    """Parts of this guide that are missing, in page order. Empty for a guide that has
    nothing to build on (no section titles and no sections): Generate covers it."""
    titles = snap.ai_titles
    if not titles and not snap.sections:
        return []
    by_title = snap.by_title
    questions_title, takeaway_title = llm.FIXED_SECTION_TITLES
    parts = []
    for index, title in enumerate(titles):
        if title not in by_title:
            parts.append(Part(key=f"section-{index}", kind="section",
                              label=f"“{title}”", slot=f"section-{index}",
                              anchor=f"pending-{index}", requests=1, index=index))
    q_kind = questions_kind(by_title.get(questions_title))
    closing_missing = (q_kind is None or takeaway_title not in by_title
                       or not snap.briefing)
    if closing_missing:
        parts.append(Part(key="closing", kind="closing",
                          label="questions, take-away and briefing",
                          slot="questions", anchor="questions", requests=1))
    elif q_kind != "plain":
        parts.append(Part(key="plain-questions", kind="plain-questions",
                          label="plain-language questions",
                          slot="questions", anchor="questions", requests=1))
    critical_done = (snap.critical or {}).get("status") == "complete" or q_kind == "structured"
    if not critical_done:
        parts.append(Part(key="critical", kind="critical", label="critical questions",
                          slot="critical", anchor="critical",
                          requests=1 if snap.has_claims else 2))
    return parts


def find(snap: Snapshot, key: str) -> Part | None:
    return next((part for part in missing_parts(snap) if part.key == key), None)


# --- dry-run report -------------------------------------------------------------


def _guide_rows(data_dir: Path) -> list[tuple[str, int]]:
    rows = []
    for prep in sorted(data_dir.glob("*/preparation")):
        indices = {int(p.name.split(".")[0]) for p in prep.iterdir()
                   if p.name.split(".")[0].isdigit()}
        rows += [(prep.parent.name, index) for index in sorted(indices)]
    return rows


def report(data_dir: Path | None = None) -> list[dict]:
    """For each saved guide: its status, what is missing and what generating each
    missing part costs. Reads files only."""
    if data_dir is not None:
        storage.DATA_DIR = Path(data_dir)
    out = []
    for sid, row_index in _guide_rows(Path(storage.DATA_DIR)):
        snap = Snapshot.load(sid, row_index)
        parts = missing_parts(snap)
        out.append({
            "sid": sid, "row_index": row_index,
            "status": snap.state.get("status"),
            "title": snap.source.get("title") or "",
            "parts": [{"key": p.key, "requests": p.requests} for p in parts],
            "refetch_paper": bool(parts) and not snap.has_paper_text,
            "buildable": snap.inputs_rebuildable,
        })
    return out


def format_report(rows: list[dict]) -> str:
    lines = []
    total = 0
    for row in rows:
        parts = ", ".join(f"{p['key']}({p['requests']})" for p in row["parts"]) or "—"
        notes = []
        if row["refetch_paper"]:
            notes.append("re-fetches paper")
        if row["parts"] and not row["buildable"]:
            notes.append("NOT buildable: no saved text or source")
        total += sum(p["requests"] for p in row["parts"])
        lines.append(f"{row['sid']}/{row['row_index']:<3} {str(row['status']):9} "
                     f"{row['title'][:42]:42}  {parts}"
                     + (f"  [{'; '.join(notes)}]" if notes else ""))
    with_parts = sum(1 for row in rows if row["parts"])
    lines.append(f"\n{len(rows)} guides, {with_parts} with missing parts, "
                 f"{total} AI requests to generate everything missing.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--report", action="store_true",
                        help="list missing parts of every saved guide (no LLM calls)")
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.report:
        print(format_report(report(args.data_dir)))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
