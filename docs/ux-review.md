# UX review: baseline (before the redesign)

The core job: a researcher with limited time goes from a seminar schedule to **"the questions I'll ask the speaker"**. This review measures how fast the current UI gets them there. It ranks the problems by how much each one slows that task.

**Method.** Every route and state was rendered with Playwright from real `data/sessions/` content, at 1280×800 and 390×844. That covers 29 page/state combinations and 58 captures (the very-long-title state was added after the first pass). Running and interrupted have no real example, so they were synthesised from a real complete guide; everything else is real model output.

Each capture went through three checks:
- axe-core, with WCAG 2.0/2.1/2.2 A+AA rules plus best-practice rules.
- A scripted keyboard pass: tab order, unreachable controls, focus visibility, and whether Esc closes overlays.
- A "find the questions" probe.

## Baseline numbers

| Check | Result |
|---|---|
| axe serious/critical | **58 of 58 captures fail** (`color-contrast`, 7–78 nodes per page) |
| axe minor | `aria-allowed-role` on `#chat-panel` (`<aside role="dialog">`) |
| Token contrast | 15 of 21 declared pairs fail AA |
| Keyboard reachability | **OK on every page.** Every control is reachable, the skip link is the first stop, and Esc closes the chat and the confirm dialog |
| Focus visibility | Fails on every page with a form field: 1 to 35 stops with no visible focus (details below) |
| Questions on a complete guide, desktop | 4.6 to 6.7 viewports down; the page is 8.3 to 11.5 viewports long |
| Questions on a complete guide, mobile | 8.0 to 11.5 viewports down; the page is 14.3 to 20.5 viewports long |
| Link to the questions in the first viewport | **No, on all 8 complete-guide captures** |

## Task analysis

| # | Step | Page | What the user needs | Today |
|---|---|---|---|---|
| 1 | Paste or upload the schedule; give venue and time | index | One form; know it's working | Fine. The parse spinner is announced |
| 2 | Check the parsed rows and choose their talks | confirm | Scan 3–30 rows quickly | Fine, but checkbox focus is invisible (see P6) |
| 3 | Find the talk they're preparing for | session | See which talk is next and whether its guide is ready | **Slow** (P3) |
| 4 | Generate the guide if needed (82–127 s in real data) | prepare | Know what is happening and when the questions arrive | **Ambiguous** (P4, P5) |
| 5 | Find the questions | prepare | Reach them in one step | **4.6–11.5 screens of scrolling** (P1) |
| 6 | Read and choose questions; check the evidence for the ones they'll ask | prepare | Scan the question stems, then expand one | **No way to skim** (P2) |
| 7 | Read up (briefing, take-away, sections) as time allows | prepare | Comfortable long-form reading | Bold rounded type, dock overlaps the text (P7, P8) |

The critical path is steps 3 → 5 → 6, and the current UI is slowest there.

## Ranked problems (most time lost on the core task first)

### P1. The questions are the last thing on the page, and there's no shortcut to them
The prepare page puts the questions second to last: after the executive briefing, the prerequisites and 5–8 sections of about 1.1k characters each.

| Guide | Questions start (desktop) | Questions start (mobile) |
|---|---|---|
| complete-rich (847457/0) | 3,978 px (5.0 viewports) | 7,268 px (8.6) |
| complete-dropped (806915/14) | 4.6 | 8.0 |
| complete-nonarxiv (935746/7) | 5.1 | 9.1 |
| complete-old, 10 sections (935746/0) | 6.7 | 11.5 |

The only link to the questions is entry 6–9 in the desktop sidebar ("On this page"), and it is below the fold. On mobile the sidebar contents are `display:none` (`prepare.html:55`), so there is **no navigation at all** and the reader has to scroll through every section.
*Heuristics: H7 flexibility & efficiency, H6 recognition over recall, H8 aesthetic & minimalist design.*
Screens: `prepare-complete-*-{desktop,mobile}.png`.

### P2. Each question is a wall of text; you can't skim the stems
Each question renders as: the bold question, the tag and the claim target (including raw LaTeX labels such as `Proposition prop:feature_concat`), a quote, *Why it matters*, *An answer that would change my view* and *Beyond the rebuttal*. All of it is expanded and shares one indent and colour.
- One question takes about 700 px on desktop and about 1,250 px on mobile.
- The seven questions in complete-rich take about 5,000 px on desktop and about 8,700 px on mobile.
- To choose which questions to ask, a reader has to read all of that, because the stems don't stand out from the evidence.
- Unverified quotes (`flagged`) are marked only by an italic sentence.

There is no way to copy the questions for a notebook.
*H8, H6, H7.* Screen: `prepare-complete-rich-desktop.png` (y ≈ 3,980–9,000).

### P3. The session page doesn't say which guides are ready or which talk is next
- Every talk's button says **"Prepare"**. Its state is carried only by a glyph that is `aria-hidden` (✓, II, !, a spinner) plus its colour and a `title` tooltip, so the button reads "Prepare" in every state (H1 visibility of system status; WCAG 1.4.1, colour is not the only signal; 1.3.1).
- A ready guide gets no "open the questions" action, so the next click lands on the guide's first screen. That is the briefing (P1).
- Past talks come first. In the 30-talk schedule the next talk is the 6th date group, about 1,540 px down (nearly two viewports) on desktop. Its green highlight is the only marker.
- Past rows are dimmed grey and fail contrast.

*H1, H6, H7.* Screens: `session-desktop.png`, `session-long-*.png`, `session-states-*.png`.

### P4. Generation states are ambiguous or contradictory
- **Paused** shows a "Paused" panel **and** the empty-state heading "No preparation guide yet." under it (`prepare-paused`). Those two messages contradict each other (H1, H4 consistency).
- **Interrupted** looks almost the same as paused. The only difference is one grey sentence; the panel, the colour and the button are identical. The two states need different expectations (the server restarted) but look the same.
- **Running** has a checklist of AI sections that leaves out the questions and the take-away. A reader who opened the page for the questions can't tell they arrive in the last request (H1).
- The "On this page" table of contents repeats the checklist with the emphasis inverted: pending titles are dark ink and finished ones are grey (`prepare-running-desktop.png`).
- Tokens and duration show twice (in the panel and the sidebar). Token counts are low-value detail placed above the content (H8).

### P5. The error and the way to fix it are far apart
- **No arXiv match** (`prepare-error-nomatch`): the alert says "Paste an arXiv URL or ID and try again", but the field is about 250 px lower, under the contradictory heading "No preparation guide yet.". The field isn't focused.
- At 1280×800 the **"Generate preparation" button is hidden under the "Ask about this paper" dock** (H9 help users recover, H5 error prevention).
- The sidebar shows "Tokens consumed: 0 / Duration: 0.0s", which is noise in an error state.
- **Download failed** (`prepare-error-download`) shows the same layout. Its error message doesn't point at the PDF URL that was tried, even though that URL is pre-filled below.

### P6. Accessibility failures, which block the "done" criteria
- **Contrast (serious, every page).** Failing elements:
  - Nav links in `#777`: 4.48:1.
  - `.eyebrow` and `.muted` text: 4.48:1, and 4.18:1 on `#f7f7f7`.
  - The green h1 and brand `#3c8c00`: 4.25:1.
  - Success badge: 3.82:1.
  - Primary buttons, white on `#58cc02`: 2.09:1.
  - The done-dots and spinner, and inline `code` on grey.
- **Focus not visible (WCAG 2.4.7 / 2.4.11).** `input:focus-visible { outline: none }` (`base.html:123`) replaces the ring with a border change to `#1cb0f6`, which is 2.44:1 against white.
  - Checkboxes get no visible change at all: 35 invisible stops on `confirm-long`, and 8 on `confirm`.
  - Text fields on index, confirm, edit, settings and every prepare state are also affected.
- **Non-text contrast (1.4.11).** Control borders `#afafaf` are 2.19:1. Card and input outlines `#e5e5e5` are 1.26:1. The progress fill against its track is 1.66:1.
- **ARIA.** `<aside role="dialog">` triggers `aria-allowed-role` (minor). Focus management itself is fine: Esc closes the chat and returns focus to the toggle.

### P7. The type is set for a game, not for long technical reading
- Nunito, a rounded display face, is used for everything, including about 1.1k-character technical sections.
- The executive briefing is set in **bold 700 at 19 px** inside a bordered box. That is the paragraph read first, and it's the hardest to read.
- Labels are uppercase with letter-spacing everywhere (nav, eyebrows, card titles, buttons). The h1 is 48 px green 900.
- The prose measure (72ch max) is close to the target, but the line-height, list spacing and blockquote styling aren't tuned for prose. Quotes are grey (fails contrast), which is where the evidence for a question lives.

*H8.* Screens: any `prepare-complete-*`.

### P8. The chat dock covers content
The "Ask about this paper" pill is fixed bottom-left at both widths. It covers:
- the "Prerequisites & background" heading on desktop,
- body text in the first mobile viewport,
- the Generate button in the error and pending states.

The page reserves padding only below the footer, not around the content that scrolls behind the dock (H8; WCAG 2.4.11, focus not obscured, when tabbing to the Generate button).

### P9. On mobile the header takes about 20% of the first viewport
The nav wraps onto three rows (about 170 px of 844). The paper title then takes three lines at 48 px, so on mobile the first viewport shows almost no guide content (`prepare-complete-rich-mobile.png`).

### P10. Lower-impact issues on other pages
- **index.** The headline sells "a calendar", not preparation, so the main value isn't stated (H2 match with the real world). Recent cards say "0 guides" / "1 guide" but not which talk is next. The empty-history state of the recent list simply disappears, which is fine.
- **confirm (30 rows).** Readable and dense enough. The selected count and the submit button are at the bottom of a long list (H7).
- **history.** Fine structurally. It shares the contrast failures.
- **settings.** Clear. "Test connection" and "List models" report back through one status line, which is fine. It shares the focus failures.
- **error (404).** One sentence with no next step beyond the nav (H9).

## Heuristic matrix (state × heuristic; ✗ marks a significant violation)

| Page / state | H1 status | H2 real world | H4 consistency | H5 error prevention | H6 recognition | H7 efficiency | H8 minimalism | H9 recovery |
|---|---|---|---|---|---|---|---|---|
| index | | ✗ (calendar-first copy) | | | | | | |
| confirm | | | | | | ✗ (submit far from the list) | | |
| session | ✗ (state hidden in glyphs) | | ✗ (one label for 6 states) | | ✗ | ✗ (no "open questions") | | |
| history | | | | | | | | |
| settings / edit | | | | | | | | |
| prepare: pending | | | | | | | ✗ (dock covers the button) | |
| prepare: running | ✗ (no "questions come last") | | ✗ (TOC emphasis inverted) | | | | ✗ (tokens twice) | |
| prepare: paused | ✗ | | ✗ ("No guide yet" under "Paused") | | | | | |
| prepare: interrupted | ✗ (looks the same as paused) | | ✗ | | | | | |
| prepare: error | | | | ✗ | | | ✗ (0-token usage) | ✗ (fix far from the message) |
| prepare: partial | | | | | | | | ✗ (regenerate is at the bottom) |
| prepare: complete | | | | | ✗ | ✗ (no jump, no mobile nav) | ✗ (expanded walls) | |
| error 404 | | | | | | | | ✗ |

## What the redesign must achieve (from this review)
1. On any complete guide, a link to the questions in the first viewport at both widths, and the question stems readable without the evidence (P1, P2).
2. Session rows that name the guide state in text and offer a direct path to the questions (P3).
3. One clear callout per generation state, with the action in it. Error and fix together (P4, P5).
4. Zero axe serious/critical issues, AA tokens, and a visible focus ring on every control including checkboxes (P6).
5. A reading-grade type system: serif prose at 60–75ch, a quiet UI sans, and no uppercase-everywhere labels (P7).
6. A chat dock that never covers content or focus, and a compact mobile header (P8, P9).

## Outcome (after the redesign)

Same checks, same fixtures.

| Check | Before | After |
|---|---|---|
| Captures with axe serious/critical | 58 of 58 | **0 of 58** |
| Captures failing the keyboard pass | 36 | **0** (every control reachable, visible focus everywhere, skip link first; Esc closes the chat and the confirm dialog) |
| Token pairs failing AA | 15 of 21 | **0 of 33** |
| Questions on a complete guide, desktop | 4.6–6.7 viewports down | **0.3–0.4** |
| Questions on a complete guide, mobile | 8.0–11.5 viewports down | **0.5** |
| Link to the questions in the first viewport | never | **always** (contents rail on desktop, sticky jump bar on mobile) |
| One question (stem only, evidence collapsed) | ~700 px desktop / ~1,250 px mobile | ~240 px / ~420 px |

How each problem was addressed:
- **P1, P2.** The guide reads in this order: questions, take-away, briefing, background, sections, then "About this guide".
  - Questions render as cards built from the structured items: the stem, a tag and the claim IDs. Quote, claim, rationale and rebuttal sit behind a collapsed "Evidence and follow-ups".
  - Dropped questions are never shown. Unverified quotes are labelled.
  - "Copy questions" copies the question stems as a numbered list.
- **P3.** Each session row shows a text status chip and a state-specific action: Open questions, View progress, Resume, Retry, Finish or Prepare. The paper title is in the accessible name. A "Jump to the next talk" link handles long schedules.
- **P3, side fix.** A guide orphaned by a restart now reads as *Interrupted* on list views even before its page is opened (`state.guide_status`).
- **P4, P5.** There is one callout per state, with its action inside it. Running says that questions come last and shows placeholders where they will appear. Paused and interrupted are distinct. In the error state the fix (the URL field) sits in the error callout and is focused when no URL is stored.
- **P6, P7.** New tokens in `templates/base.html`:
  - Source Serif 4 prose at 68ch, Inter UI, IBM Plex Mono.
  - A 1.2 type scale, no uppercase labels.
  - 3px focus rings, including on checkboxes and the drop zone.
  - Control borders at 3:1 or better.
- **P8, P9.** The chat dock moved bottom-right, clear of the reading column on desktop. It is icon-only on phones, and `scroll-padding-bottom` keeps focused controls from sitting under it. On phones the site header is no longer sticky and takes two short rows.
