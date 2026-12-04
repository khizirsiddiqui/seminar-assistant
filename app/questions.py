"""Grounded speaker questions: normalisation, quote verification and rendering.

The closing request returns structured questions. Each one carries a taxonomy tag, the
claim IDs it targets, a verbatim quote, why it matters and what answer would change a
reader's view. This module checks those fields, verifies every quote by string match
against the paper's source text, drops questions whose quote is not found, and renders
the rest as Markdown that the guide's bleach allowlist keeps (no headings, tables or
images).
"""

import re
import unicodedata

TAXONOMY = ("assumption", "baseline", "generalization", "mechanism", "limitation",
            "prior-work")
TAG_LABELS = {
    "assumption": "Assumption",
    "baseline": "Baseline",
    "generalization": "Generalization",
    "mechanism": "Mechanism",
    "limitation": "Limitation",
    "prior-work": "Prior work",
}
_TAG_ALIASES = {"generalisation": "generalization", "prior": "prior-work",
                "related-work": "prior-work", "novelty": "prior-work",
                "baselines": "baseline", "assumptions": "assumption",
                "limitations": "limitation"}
MIN_QUOTE_WORDS = 4

# Typographic variants that differ between LaTeX, PDF extraction and model output.
_PUNCTUATION = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",
    "−": "-", " ": " ", " ": " ", " ": " ",
})
_BRACKETED_RE = re.compile(r"\[[^\[\]\n]{0,80}\]")
_ELLIPSIS_RE = re.compile(r"\s*(?:\[\s*(?:\.\s*){3}\]|\[\s*…\s*\]|\.\s*\.\s*\.|…)\s*")


def normalize_tag(value) -> str | None:
    if not isinstance(value, str):
        return None
    tag = re.sub(r"[\s_]+", "-", value.strip().lower())
    tag = _TAG_ALIASES.get(tag, tag)
    return tag if tag in TAXONOMY else None


def _skeleton(text: str) -> str:
    """Lower-case letters and digits only.

    Verbatim matching on this form ignores whitespace, line breaks, hyphenation at
    line ends, punctuation variants and Markdown/LaTeX emphasis, but still requires the
    same words in the same order. Bracketed citation and reference markers are removed
    first because quoting usually leaves them out."""
    text = unicodedata.normalize("NFKC", text or "").translate(_PUNCTUATION)
    text = _BRACKETED_RE.sub(" ", text)
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _collapsed(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").translate(_PUNCTUATION)
    return " ".join(text.split())


class SourceIndex:
    """Pre-normalised source text, so many quotes can be checked cheaply."""

    def __init__(self, source_text: str):
        self.available = bool((source_text or "").strip())
        self.skeleton = _skeleton(source_text)
        self.collapsed = _collapsed(source_text)

    def check(self, quote: str) -> dict:
        """``verified`` when every ellipsis-separated fragment of the quote occurs in the
        source in order (on the normalised skeleton); ``exact`` when the whole quote also
        occurs with only whitespace collapsed."""
        quote = (quote or "").strip().strip('"').strip()
        if not self.available:
            return {"verified": False, "exact": False, "reason": "no source text"}
        if len(quote.split()) < MIN_QUOTE_WORDS:
            return {"verified": False, "exact": False, "reason": "quote too short to verify"}
        fragments = [_skeleton(part) for part in _ELLIPSIS_RE.split(quote)]
        fragments = [part for part in fragments if part]
        position = 0
        for fragment in fragments:
            found = self.skeleton.find(fragment, position)
            if found == -1:
                return {"verified": False, "exact": False,
                        "reason": "quote not found in the paper text"}
            position = found + len(fragment)
        exact = len(fragments) == 1 and _collapsed(quote) in self.collapsed
        return {"verified": True, "exact": exact, "reason": ""}


def _text(value) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def normalize_claims(raw_claims) -> list[dict]:
    """Validate the claim–evidence map; IDs are made unique (``C1``, ``C2``, ...)."""
    claims = []
    seen = set()
    for index, raw in enumerate(raw_claims if isinstance(raw_claims, list) else [], start=1):
        if not isinstance(raw, dict) or not _text(raw.get("claim")):
            continue
        claim_id = _text(raw.get("id")).upper() or f"C{index}"
        if claim_id in seen:
            claim_id = f"C{index}"
        while claim_id in seen:
            claim_id += "'"
        seen.add(claim_id)
        assumptions = []
        for item in raw.get("assumptions") if isinstance(raw.get("assumptions"), list) else []:
            if isinstance(item, str) and item.strip():
                assumptions.append({"text": _text(item), "stated": False})
            elif isinstance(item, dict) and _text(item.get("text")):
                assumptions.append({"text": _text(item.get("text")),
                                    "stated": bool(item.get("stated"))})
        claims.append({
            "id": claim_id,
            "claim": _text(raw.get("claim")),
            "artifact": _text(raw.get("artifact")),
            "quote": _text(raw.get("quote")),
            "location": _text(raw.get("location")),
            "assumptions": assumptions,
        })
    return claims


def verify_claims(claims: list[dict], source: SourceIndex) -> dict:
    for claim in claims:
        check = source.check(claim.get("quote", ""))
        claim["quote_verified"] = check["verified"]
        claim["quote_exact"] = check["exact"]
    verified = sum(1 for claim in claims if claim["quote_verified"])
    return {"claims_total": len(claims), "claims_verified": verified,
            "claims_match_rate": round(verified / len(claims), 3) if claims else None}


def normalize_question(raw: dict, claim_ids: set[str], has_rebuttals: bool) -> dict:
    """Coerce one model-written question and list what is wrong with it in ``issues``."""
    issues = []
    tag = normalize_tag(raw.get("tag"))
    if tag is None:
        issues.append(f"unknown taxonomy tag {raw.get('tag')!r}")
    targets = raw.get("claim_ids")
    if isinstance(targets, str):
        targets = re.split(r"[,\s]+", targets)
    targets = [_text(t).upper() for t in targets or [] if isinstance(t, str) and t.strip()]
    unknown = [t for t in targets if t not in claim_ids]
    targets = [t for t in targets if t in claim_ids]
    if unknown:
        issues.append(f"unknown claim IDs {', '.join(unknown)}")
    if not targets:
        issues.append("targets no claim in the claim map")
    question = {
        "tag": tag or "",
        "claim_ids": targets,
        "question": _text(raw.get("question")),
        "quote": _text(raw.get("quote")).strip('"'),
        "location": _text(raw.get("location")),
        "why_it_matters": _text(raw.get("why_it_matters")),
        "decisive_answer": _text(raw.get("decisive_answer")),
        "beyond_rebuttal": _text(raw.get("beyond_rebuttal")),
    }
    for key in ("question", "quote", "why_it_matters", "decisive_answer"):
        if not question[key]:
            issues.append(f"missing {key}")
    if has_rebuttals and not question["beyond_rebuttal"]:
        issues.append("does not say how it goes past the authors' rebuttal")
    question["issues"] = issues
    return question


def _escape(text: str) -> str:
    return text.replace("*", "\\*").replace("_", "\\_")


def _target_text(claim_ids: list[str], claims_by_id: dict[str, dict],
                 escape: bool = True) -> str:
    """``C2 (Table 2): <claim>`` for each targeted claim, so the ID is readable without
    the claim map; IDs missing from the map are shown bare. ``escape=False`` gives
    plain text for HTML templates instead of Markdown."""
    esc = _escape if escape else str
    parts = []
    for claim_id in claim_ids:
        claim = claims_by_id.get(claim_id)
        if not claim or not claim.get("claim"):
            parts.append(claim_id)
            continue
        artifact = (claim.get("artifact") or "").strip()
        if artifact.lower() in ("", "none", "n/a"):
            evidence = " (asserted without direct evidence)" if artifact else ""
        else:
            evidence = f" ({esc(artifact)})"
        parts.append(f"{claim_id}{evidence}: {esc(claim['claim'].rstrip('. '))}")
    return "; ".join(parts)


def _render_one(number: int, question: dict, unverified: bool,
                claims_by_id: dict[str, dict]) -> str:
    label = TAG_LABELS.get(question["tag"], "Question")
    targets = _target_text(question["claim_ids"], claims_by_id)
    meta = f"*{label}*" + (f" · targets {targets}" if targets else "")
    quote = question["quote"].replace("*", "\\*")
    location = f" ({question['location']})" if question["location"] else ""
    lines = [f"{number}. **{question['question']}**", "", f"    {meta}", "",
             f"    > “{quote}”{location}", ""]
    if unverified:
        lines += ["    *This quote was not found verbatim in the paper text; check it "
                  "before you ask.*", ""]
    lines += [f"    *Why it matters:* {question['why_it_matters']}", "",
              f"    *An answer that would change my view:* {question['decisive_answer']}", ""]
    if question["beyond_rebuttal"]:
        lines += [f"    *Beyond the rebuttal:* {question['beyond_rebuttal']}", ""]
    return "\n".join(lines)


def render_markdown(questions: list[dict], flagged: bool = False,
                    claims: list[dict] | None = None) -> str:
    """Numbered list, one block per question. Only paragraphs, emphasis, ordered lists
    and blockquotes are used, which all survive the guide's sanitiser. Each targeted
    claim ID is followed by the claim and its evidence from ``claims``."""
    claims_by_id = {claim["id"]: claim for claim in claims or [] if claim.get("id")}
    blocks = []
    if flagged:
        blocks.append("*None of these quotes could be matched verbatim in the paper text; "
                      "verify them before relying on the questions.*\n")
    blocks += [_render_one(i, q, flagged, claims_by_id) for i, q in enumerate(questions, start=1)]
    return "\n".join(blocks).strip()


def rerender(items: list[dict], claims: list[dict]) -> str:
    """Render saved, already-verified questions again (no LLM call), keeping the
    original drop/flag decisions."""
    shown = [q for q in items if not q.get("dropped")]
    flagged = bool(shown) and not any(q.get("quote_verified") for q in shown)
    return render_markdown(shown, flagged=flagged, claims=claims)


def cards(items: list[dict], claims: list[dict] | None = None) -> dict:
    """Saved structured questions as plain data for the guide's question cards.

    Same selection as ``rerender``: dropped questions are hidden, and if no shown
    quote was verified every card carries the unverified warning."""
    claims_by_id = {claim["id"]: claim for claim in claims or [] if claim.get("id")}
    shown = [q for q in items if isinstance(q, dict) and not q.get("dropped") and q.get("question")]
    flagged = bool(shown) and not any(q.get("quote_verified") for q in shown)
    out = []
    for number, q in enumerate(shown, start=1):
        claim_ids = list(q.get("claim_ids") or [])
        out.append({
            "number": number,
            "question": q.get("question", ""),
            "tag": q.get("tag", ""),
            "tag_label": TAG_LABELS.get(q.get("tag", ""), "Question"),
            "claim_ids": claim_ids,
            "targets": _target_text(claim_ids, claims_by_id, escape=False),
            "quote": q.get("quote", ""),
            "location": q.get("location", ""),
            "unverified": flagged or q.get("quote_verified") is False,
            "why_it_matters": q.get("why_it_matters", ""),
            "decisive_answer": q.get("decisive_answer", ""),
            "beyond_rebuttal": q.get("beyond_rebuttal", ""),
        })
    return {"cards": out, "flagged": flagged, "hidden": len(items) - len(shown)}


def finalize(raw_questions: list, claims: list[dict], source_text: str,
             has_rebuttals: bool = False) -> dict:
    """Normalise, verify and render the closing request's questions.

    Questions whose quote does not match the source are dropped from the rendered
    section (they stay in ``items`` with ``dropped: True``). If no quote matches at all,
    every question is shown with a warning instead, so the section is never empty.
    Returns ``items``, ``markdown`` and ``verification`` (the match rates)."""
    claim_ids = {claim["id"] for claim in claims}
    source = SourceIndex(source_text)
    items = []
    for raw in raw_questions:
        if not isinstance(raw, dict):
            continue
        question = normalize_question(raw, claim_ids, has_rebuttals)
        if not question["question"]:
            continue
        check = source.check(question["quote"])
        question["quote_verified"] = check["verified"]
        question["quote_exact"] = check["exact"]
        if not check["verified"]:
            question["issues"].append(check["reason"])
        items.append(question)
    if not items:
        raise ValueError("LLM preparation response has no usable questions.")

    verified = [q for q in items if q["quote_verified"]]
    shown = verified or items
    for question in items:
        question["dropped"] = question not in shown
    verification = {
        "questions_total": len(items),
        "questions_verified": len(verified),
        "questions_exact": sum(1 for q in items if q["quote_exact"]),
        "match_rate": round(len(verified) / len(items), 3),
        "exact_rate": round(sum(1 for q in items if q["quote_exact"]) / len(items), 3),
        "dropped": sum(1 for q in items if q["dropped"]),
        "flagged": len(verified) == 0,
        "with_issues": sum(1 for q in items if q["issues"]),
    }
    return {"items": items,
            "markdown": render_markdown(shown, flagged=not verified, claims=claims),
            "verification": verification}
