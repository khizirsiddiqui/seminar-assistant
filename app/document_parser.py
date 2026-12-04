"""Document parsing helpers.

This module mirrors the omp ``markit`` converter behaviour in Python:

* PDFs are converted to plain-text Markdown with ``<!-- Page N -->`` page
  markers, basic dehyphenation, and empty-page detection.
* HTML pages are converted to Markdown with trafilatura (Readability-style
  extraction).  If trafilatura is unavailable or returns nothing, a simple
  tag-stripping fallback is used.
"""
from __future__ import annotations

import re

try:
    import pymupdf as fitz  # PyMuPDF

    HAS_FITZ = True
except Exception:  # pragma: no cover - exercised only when deps are missing
    try:
        import fitz  # older PyMuPDF releases expose this name

        HAS_FITZ = True
    except Exception:  # pragma: no cover - exercised only when deps are missing
        HAS_FITZ = False

try:
    import trafilatura

    HAS_TRAFILATURA = True
except Exception:  # pragma: no cover - exercised only when deps are missing
    HAS_TRAFILATURA = False


def _clean_title(title: str) -> str:
    """Return a stripped metadata title, dropping filename-like values."""
    title = (title or "").strip()
    if title.lower().endswith(".pdf"):
        return ""
    return title


def _normalize_pdf_text(text: str) -> str:
    """Wrap page-level PDF text into continuous paragraphs.

    ``page.get_text("text")`` usually emits one line per visual line.  We
    dehyphenate line-wrapped words and join the remaining single newlines so
    LLM prompts receive flowing prose rather than ragged line breaks.
    """
    # Join a trailing hyphen with the next line before newlines are collapsed.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse single line breaks inside paragraphs, but keep blank-line
    # paragraph separators intact.
    text = re.sub(r"(?<=\S)\n(?=\S)", " ", text)
    # Normalise accidental spacing left around the join.
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _page_link_items(page) -> list[tuple[str, str]]:
    """Return ``(label, url)`` pairs for hyperlink annotations on a page.

    ``get_text("text")`` does not include link targets, so without this step
    URLs that only exist as clickable PDF annotations would never reach the
    LLM.  We group all link rectangles by URL and rebuild the visible label
    from the words they cover.
    """
    words = page.get_text("words")
    groups: dict[str, list] = {}
    for link in page.links() or []:
        uri = link.get("uri") or ""
        if link.get("kind") != 2 or not uri:
            continue
        if not (uri.startswith("http://") or uri.startswith("https://")):
            continue
        rect = fitz.Rect(link.get("from") or (0, 0, 0, 0))
        groups.setdefault(uri, []).append(rect)

    items = []
    for uri, rects in groups.items():
        covered = []
        for word in words:
            word_rect = fitz.Rect(word[:4])
            if any(word_rect.intersects(rect) for rect in rects):
                covered.append((word[1], word[0], word[4]))
        covered.sort(key=lambda item: (round(item[0], 1), item[1]))

        label = ""
        for _, _, word in covered:
            if label.endswith("-"):
                label += word
            elif label:
                label += " " + word
            else:
                label = word
        label = re.sub(r"\s+", " ", label).strip()
        items.append((label or uri, uri))
    return items


def _page_links_markdown(page) -> str:
    """Render a page's hyperlinks as a compact markdown list."""
    items = _page_link_items(page)
    if not items:
        return ""
    lines = ["Links:"]
    for label, uri in items:
        # Escape closing brackets in labels so malformed links don't break
        # the markdown passed to the LLM.
        safe_label = label.replace("]", r"\]").replace("[", r"\[")
        lines.append(f"- [{safe_label}]({uri})")
    return "\n".join(lines)


def pdf_to_markdown(data: bytes) -> dict:
    """Convert PDF bytes to omp-style markdown.

    Returns a dict with ``markdown``, ``title`` and ``pages_needing_ocr``.
    """
    if not HAS_FITZ:
        raise RuntimeError("PDF conversion failed: PyMuPDF is not available.")

    try:
        doc = fitz.open(stream=data, filetype="pdf")
        if not doc.is_pdf:
            # PyMuPDF can opportunistically open other formats even when
            # filetype="pdf" is requested.  Preserve the previous
            # behaviour of treating non-PDF downloads as conversion failures.
            raise RuntimeError("not a PDF document")
    except Exception as exc:
        # Ensure a document opened before the not-PDF check is closed.
        if "doc" in locals():
            doc.close()
        raise RuntimeError(f"PDF conversion failed: {exc}") from exc

    try:
        pages = []
        pages_needing_ocr = []

        for page_number, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            if not raw_text.strip():
                pages_needing_ocr.append(page_number)
            page_text = _normalize_pdf_text(raw_text)
            links_markdown = _page_links_markdown(page)
            if links_markdown:
                page_text = f"{page_text}\n\n{links_markdown}" if page_text else links_markdown
            pages.append(
                f"<!-- Page {page_number} -->\n\n"
                f"{page_text}"
            )

        markdown = "\n\n".join(pages).strip()
        title = _clean_title(doc.metadata.get("title", "")) if doc.metadata else ""
        return {
            "markdown": markdown,
            "title": title,
            "pages_needing_ocr": pages_needing_ocr,
        }
    finally:
        doc.close()


def _html_to_text(body: bytes) -> str:
    """Minimal HTML-to-text fallback used when trafilatura is unavailable."""
    html = body.decode("utf-8", errors="replace")
    html = re.sub(r"(?is)<(script|style)\b[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?s)<[^>]+>", " ", html)
    html = html.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    html = re.sub(r"&#\d+;", " ", html)
    return re.sub(r"\s+", " ", html).strip()


def _html_title(body: bytes) -> str:
    html = body.decode("utf-8", errors="replace")
    match = re.search(r"(?is)<title\b[^>]*>(.*?)</title>", html)
    if not match:
        return ""
    title = re.sub(r"(?s)<[^>]+>", " ", match.group(1))
    title = re.sub(r"\s+", " ", title).strip()
    # Strip common site suffixes such as " | Nature" or " - Springer".
    title = re.split(r"\s+[|\-–—]+\s*", title, maxsplit=1)[0].strip()
    return title


def html_to_markdown(body: bytes, url: str = "") -> dict:
    """Convert HTML bytes to omp-style article Markdown.

    Returns a dict with ``markdown`` and ``title``.  If trafilatura cannot
    extract an article (or is not installed), the fallback is the previous
    simple tag-stripping implementation.
    """
    html = body.decode("utf-8", errors="replace")
    markdown = ""

    if HAS_TRAFILATURA:
        try:
            extracted = trafilatura.extract(
                html,
                output_format="markdown",
                include_links=False,
                include_tables=True,
                url=url,
                favor_recall=True,
            )
            if extracted:
                markdown = extracted.strip()
        except Exception:
            # Fall back to the simple extractor rather than failing the whole
            # document fetch because of a parsing library hiccup.
            pass

    if not markdown:
        markdown = _html_to_text(body)

    return {"markdown": markdown, "title": _html_title(body)}

# --- LaTeX source -----------------------------------------------------------
#
# arXiv e-prints ship the authors' LaTeX. The helpers below pick the main file,
# inline ``\input``/``\include``, drop comments, and turn the body into readable
# Markdown-ish text (appendices included) that keeps math as written.

_TEX_COMMENT_RE = re.compile(r"(?<!\\)%.*")
_TEX_INPUT_RE = re.compile(r"\\(?:input|include|subfile)\s*\{([^}]+)\}")
_TEX_INPUT_BARE_RE = re.compile(r"\\input\s+([A-Za-z0-9_./-]+)")
_TEX_MAX_INCLUDE_DEPTH = 10


def strip_tex_comments(text: str) -> str:
    text = re.sub(r"\\begin\{comment\}.*?\\end\{comment\}", "", text, flags=re.DOTALL)
    lines = [_TEX_COMMENT_RE.sub("", line) for line in text.splitlines()]
    text = "\n".join(lines)
    # ``\iffalse ... \fi`` is the usual way to hide drafts; it never reaches the PDF.
    return re.sub(r"\\iffalse\b.*?\\fi\b", "", text, flags=re.DOTALL)


def _resolve_tex_name(files: dict[str, str], base_dir: str, name: str) -> str | None:
    import posixpath

    name = name.strip()
    for root in (base_dir, ""):
        for candidate in (name, f"{name}.tex"):
            path = posixpath.normpath(posixpath.join(root, candidate)) if root else \
                posixpath.normpath(candidate)
            if path in files:
                return path
    return None


def _main_tex_name(files: dict[str, str]) -> str | None:
    scored = []
    for name, text in files.items():
        if not name.lower().endswith(".tex"):
            continue
        body = strip_tex_comments(text)
        if "\\documentclass" in body and "\\begin{document}" in body:
            scored.append((len(_TEX_INPUT_RE.findall(body)), len(body), name))
    if not scored:
        return None
    return max(scored)[2]


def flatten_latex(files: dict[str, str]) -> str | None:
    """Return the main ``.tex`` file with every ``\\input``/``\\include`` inlined and
    comments removed, or ``None`` when no main file (``\\documentclass`` plus
    ``\\begin{document}``) exists. Files the main document never includes (backups,
    unused drafts) are ignored."""
    import posixpath

    main = _main_tex_name(files)
    if main is None:
        return None

    def expand(name: str, depth: int, stack: tuple[str, ...]) -> str:
        text = strip_tex_comments(files[name])
        if depth >= _TEX_MAX_INCLUDE_DEPTH:
            return text
        base_dir = posixpath.dirname(main)

        def replace(match: re.Match) -> str:
            target = _resolve_tex_name(files, base_dir, match.group(1))
            if target is None or target in stack:
                return ""
            return "\n" + expand(target, depth + 1, stack + (target,)) + "\n"

        text = _TEX_INPUT_RE.sub(replace, text)
        return _TEX_INPUT_BARE_RE.sub(replace, text)

    return expand(main, 0, (main,))


def _brace_end(text: str, start: int) -> int:
    """Index just past the group opened by ``text[start] == '{'`` (or -1)."""
    depth = 0
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def _replace_command(text: str, names: tuple[str, ...], render, nargs: int = 1) -> str:
    """Replace ``\\name*[opt]{arg}...`` (balanced braces) with ``render(*args)``."""
    pattern = re.compile(r"\\(" + "|".join(map(re.escape, names)) + r")\*?(?![A-Za-z@])")
    out = []
    pos = 0
    for match in pattern.finditer(text):
        if match.start() < pos:
            continue
        i = match.end()
        while i < len(text) and text[i] in " \t":
            i += 1
        while i < len(text) and text[i] == "[":
            close = text.find("]", i)
            if close == -1:
                break
            i = close + 1
        args = []
        for _ in range(nargs):
            while i < len(text) and text[i] in " \t\n":
                i += 1
            if i >= len(text) or text[i] != "{":
                break
            end = _brace_end(text, i)
            if end == -1:
                break
            args.append(text[i + 1:end - 1])
            i = end
        if len(args) != nargs:
            continue
        out.append(text[pos:match.start()])
        out.append(render(*args))
        pos = i
    out.append(text[pos:])
    return "".join(out)


_MACRO_DEF_RE = re.compile(r"\\(?:re|provide)?newcommand\*?|\\def(?=\s*\\)")


def _user_macros(preamble: str) -> dict[str, tuple[int, str]]:
    """``\\newcommand``/``\\def`` definitions as ``name -> (argument count, body)``.

    Papers name their method with macros (``\\newcommand{\\ours}{RegViT}``) and hide
    superseded wording with ones like ``\\newcommand{\\old}[1]{}``; expanding them keeps
    sentences whole and drops text the PDF never shows."""
    macros: dict[str, tuple[int, str]] = {}
    for match in _MACRO_DEF_RE.finditer(preamble):
        i = match.end()
        name_match = re.match(r"\s*\{?\s*\\([A-Za-z@]+)\s*\}?", preamble[i:])
        if not name_match:
            continue
        name = name_match.group(1)
        i += name_match.end()
        nargs = 0
        count_match = re.match(r"\s*\[(\d)\]", preamble[i:])
        if count_match:
            nargs = int(count_match.group(1))
            i += count_match.end()
            default_match = re.match(r"\s*\[[^\]]*\]", preamble[i:])
            if default_match:
                i += default_match.end()
        while i < len(preamble) and preamble[i] in " \t\n":
            i += 1
        if i >= len(preamble) or preamble[i] != "{":
            continue
        end = _brace_end(preamble, i)
        if end == -1:
            continue
        value = preamble[i + 1:end - 1]
        if len(value) > 500:
            continue
        macros[name] = (nargs, value.replace("\\xspace", ""))
    return macros


def _expand_macros(body: str, macros: dict[str, tuple[int, str]]) -> str:
    for _ in range(3):
        before = body
        for name, (nargs, value) in macros.items():
            if "\\" + name not in body:
                continue
            if nargs == 0:
                body = re.sub(r"\\" + re.escape(name) + r"(?![A-Za-z@])(?:\{\})?",
                              lambda _m, v=value: v, body)
                continue

            def render(*args, v=value):
                for index, arg in enumerate(args, start=1):
                    v = v.replace(f"#{index}", arg)
                return v

            body = _replace_command(body, (name,), render, nargs=nargs)
        if body == before:
            break
    return body


def _drop_table_specs(body: str) -> str:
    """Remove the column spec after ``\\begin{tabular}`` (which may nest braces)."""
    pattern = re.compile(r"\\begin\{(tabular\*?|tabularx|array|longtable)\}")
    out = []
    pos = 0
    for match in pattern.finditer(body):
        if match.start() < pos:
            continue
        i = match.end()
        groups = 2 if match.group(1) in ("tabular*", "tabularx") else 1
        option = re.match(r"\s*\[[^\]]*\]", body[i:])
        if option:
            i += option.end()
        for _ in range(groups):
            while i < len(body) and body[i] in " \t\n":
                i += 1
            if i < len(body) and body[i] == "{":
                end = _brace_end(body, i)
                if end == -1:
                    break
                i = end
        out.append(body[pos:match.start()])
        out.append("\n")
        pos = i
    out.append(body[pos:])
    return "".join(out)


_TEX_SECTIONS = (("section", "## "), ("subsection", "### "), ("subsubsection", "#### "))
_TEX_STYLE_COMMANDS = ("textbf", "textit", "emph", "texttt", "textsc", "textsf", "textrm",
                       "underline", "mbox", "textnormal", "textup", "textmd", "uline",
                       "hbox", "text")
_TEX_CITE_COMMANDS = ("cite", "citep", "citet", "citealp", "citealt", "citeauthor",
                      "citeyear", "autocite", "parencite", "textcite", "citenum")
_TEX_REF_COMMANDS = ("ref", "cref", "Cref", "autoref", "eqref", "pageref", "nameref")
_TEX_DROP_COMMANDS = ("label", "includegraphics", "vspace", "hspace", "bibliographystyle",
                      "bibliography", "addbibresource", "thispagestyle", "pagestyle",
                      "phantom", "hypersetup", "color", "marginpar", "todo")
_TEX_DROP_TWO_ARG_COMMANDS = ("setlength", "addtolength", "newcommand", "renewcommand",
                              "setcounter", "addtocounter")
_TEX_THEOREM_ENVS = ("theorem", "lemma", "proposition", "corollary", "definition",
                     "assumption", "remark", "claim", "conjecture", "example", "proof",
                     "hypothesis")
_TEX_MATH_ENVS = ("equation", "align", "gather", "multline", "eqnarray", "displaymath",
                  "math", "flalign", "alignat")
_TEX_ESCAPES = {"\\&": "&", "\\%": "%", "\\$": "$", "\\_": "_", "\\#": "#",
                "\\{": "{", "\\}": "}"}


def latex_to_markdown(source: str) -> str:
    """Convert flattened LaTeX into readable text for the model and for quote checks.

    Sections become Markdown headings (the appendix included), captions and footnotes
    are kept, citations become ``[cite: key]`` and cross-references ``[label]``; math is
    left as written."""
    source = strip_tex_comments(source)
    begin = source.find("\\begin{document}")
    preamble = source[:begin] if begin != -1 else ""
    body = source[begin + len("\\begin{document}"):] if begin != -1 else source
    end = body.find("\\end{document}")
    if end != -1:
        body = body[:end]

    body = _expand_macros(body, _user_macros(preamble))

    # Protect math so command stripping below leaves formulas intact.
    math: list[str] = []

    def stash(match: re.Match) -> str:
        math.append(match.group(0))
        return f"\x00{len(math) - 1}\x00"

    env_names = "|".join(_TEX_MATH_ENVS)
    body = re.sub(r"\\begin\{(" + env_names + r")\*?\}.*?\\end\{\1\*?\}", stash, body,
                  flags=re.DOTALL)
    body = re.sub(r"\\\[.*?\\\]|\\\(.*?\\\)|\$\$.*?\$\$|(?<!\\)\$.+?(?<!\\)\$", stash, body,
                  flags=re.DOTALL)

    body = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", body,
                  flags=re.DOTALL)
    body = re.sub(r"\\begin\{abstract\}", "\n\n## Abstract\n\n", body)
    body = re.sub(r"\\end\{abstract\}", "\n\n", body)
    body = re.sub(r"\\appendix\b", "\n\n## Appendix\n\n", body)
    for name, prefix in _TEX_SECTIONS:
        body = _replace_command(body, (name,),
                                lambda title, p=prefix: f"\n\n{p}{' '.join(title.split())}\n\n")
    body = _replace_command(body, ("paragraph", "subparagraph"),
                            lambda title: f"\n\n**{' '.join(title.split())}** ")
    body = _replace_command(body, ("caption",), lambda text: f"\n\nCaption: {text}\n\n")
    body = _replace_command(body, ("footnote",), lambda text: f" (Footnote: {text})")
    body = _replace_command(body, _TEX_CITE_COMMANDS,
                            lambda keys: f"[cite: {', '.join(k.strip() for k in keys.split(','))}]")
    body = _replace_command(body, _TEX_REF_COMMANDS, lambda label: f"[{label.strip()}]")
    body = _replace_command(body, ("href",), lambda url, text: f"{text} ({url})", nargs=2)
    body = _replace_command(body, ("url",), lambda url: url)
    body = _replace_command(body, _TEX_DROP_TWO_ARG_COMMANDS, lambda *_args: "", nargs=2)
    body = _replace_command(body, _TEX_DROP_COMMANDS, lambda _arg: "")
    body = _replace_command(body, ("multicolumn", "multirow"), lambda _n, _spec, text: text,
                            nargs=3)
    body = _replace_command(body, ("textcolor", "colorbox", "scalebox"),
                            lambda _color, text: text, nargs=2)
    body = _replace_command(body, ("resizebox",), lambda _w, _h, content: content, nargs=3)
    for _ in range(4):
        body = _replace_command(body, _TEX_STYLE_COMMANDS, lambda text: text)

    theorem_names = "|".join(_TEX_THEOREM_ENVS)
    body = re.sub(r"\\begin\{(" + theorem_names + r")\*?\}(?:\[([^\]]*)\])?",
                  lambda m: f"\n\n**{m.group(1).capitalize()}"
                            f"{' (' + m.group(2) + ')' if m.group(2) else ''}.** ",
                  body)
    body = _drop_table_specs(body)
    body = re.sub(r"\\item\s*(?:\[([^\]]*)\])?",
                  lambda m: f"\n- {m.group(1) + ' ' if m.group(1) else ''}", body)
    body = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?", "\n", body)

    for escape, char in _TEX_ESCAPES.items():
        body = body.replace(escape, char)
    body = body.replace("\\\\", "\n").replace("~", " ")
    body = body.replace("``", '"').replace("''", '"')
    # Any remaining command keeps its argument text and loses its name.
    body = re.sub(r"\\[A-Za-z@]+\*?(?:\[[^\]]*\])?", "", body)
    body = re.sub(r"\\[,;:! ]", " ", body)
    body = re.sub(r"(?<!\\)[{}]", "", body)

    body = re.sub(r"\x00(\d+)\x00", lambda m: math[int(m.group(1))], body)
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r" *\n *", "\n", body)
    # Rows of an image grid leave lines holding only column separators.
    body = re.sub(r"^[&\s]*&[&\s]*$", "", body, flags=re.MULTILINE)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()
