"""Grounded questions: quote verification, validation and bleach-safe rendering."""

import pytest

from app import questions
from app.main import render_markdown

SOURCE = """## Introduction

We find that high-norm tokens appear in low-informative back-
ground areas of images [cite: darcet2023]. Registers remove these artifacts — entirely.

**Table 2** shows that DINOv2+reg improves object discovery by 20 points.
"""
CLAIMS = [{"id": "C1", "claim": "Registers remove artifacts.", "artifact": "Figure 1",
           "quote": "Registers remove these artifacts", "location": "Introduction",
           "assumptions": []},
          {"id": "C2", "claim": "Discovery improves.", "artifact": "Table 2",
           "quote": "invented sentence that is not in the paper", "location": "Results",
           "assumptions": []}]


def _q(quote, **overrides):
    base = {"tag": "mechanism", "claim_ids": ["C1"], "question": "Why do registers help?",
            "quote": quote, "location": "Introduction",
            "why_it_matters": "C1 is the headline.",
            "decisive_answer": "Artifacts persisting with registers would undercut C1."}
    base.update(overrides)
    return base


@pytest.mark.parametrize("quote", [
    # whitespace, line-end hyphenation and a citation marker the quote leaves out
    "high-norm tokens appear in low-informative background areas of images.",
    # typographic dash vs ASCII, smart quotes around the quote
    "“Registers remove these artifacts - entirely.”",
    # Markdown emphasis in the source
    "Table 2 shows that DINOv2+reg improves object discovery",
    # ellipsis between two verbatim fragments, in order
    "We find that high-norm tokens appear ... Registers remove these artifacts",
])
def test_quotes_match_despite_formatting(quote):
    assert questions.SourceIndex(SOURCE).check(quote)["verified"] is True


@pytest.mark.parametrize("quote, reason", [
    ("Registers add these artifacts entirely.", "not found"),
    ("Registers remove these artifacts ... We find that high-norm tokens", "not found"),
    ("Registers remove", "too short"),
])
def test_paraphrases_reordered_and_short_quotes_fail(quote, reason):
    check = questions.SourceIndex(SOURCE).check(quote)
    assert check["verified"] is False
    assert reason in check["reason"]


def test_exact_flag_only_for_whitespace_identical_quotes():
    index = questions.SourceIndex(SOURCE)
    assert index.check("Registers remove these artifacts — entirely.")["exact"] is True
    assert index.check("Registers remove these artifacts - entirely.")["exact"] is True
    assert index.check("high-norm tokens appear in low-informative background areas")["exact"] is False


def test_finalize_drops_unverified_questions_and_records_match_rate():
    raw = [_q("Registers remove these artifacts — entirely."),
           _q("A sentence the model made up about registers.", question="Made up?"),
           _q("Table 2 shows that DINOv2+reg improves object discovery",
              tag="Baseline", claim_ids=["C2"], question="Which baselines?")]

    result = questions.finalize(raw, CLAIMS, SOURCE)

    verification = result["verification"]
    assert verification["questions_total"] == 3
    assert verification["questions_verified"] == 2
    assert verification["match_rate"] == pytest.approx(0.667)
    assert verification["dropped"] == 1 and verification["flagged"] is False
    assert [q["dropped"] for q in result["items"]] == [False, True, False]
    assert result["items"][2]["tag"] == "baseline"
    assert "Made up?" not in result["markdown"]
    assert "**Why do registers help?**" in result["markdown"]
    assert "2. **Which baselines?**" in result["markdown"]


def test_finalize_flags_instead_of_emptying_when_no_quote_matches():
    result = questions.finalize([_q("Nothing like this appears in the paper text.")],
                                CLAIMS, SOURCE)
    assert result["verification"]["flagged"] is True
    assert result["verification"]["match_rate"] == 0
    assert "could be matched verbatim" in result["markdown"]
    assert "not found verbatim" in result["markdown"]


def test_finalize_records_tag_claim_and_rebuttal_issues():
    raw = [_q("Registers remove these artifacts", tag="vibes", claim_ids=["C9"])]
    item = questions.finalize(raw, CLAIMS, SOURCE, has_rebuttals=True)["items"][0]
    assert item["tag"] == "" and item["claim_ids"] == []
    assert any("unknown taxonomy tag" in issue for issue in item["issues"])
    assert any("C9" in issue for issue in item["issues"])
    assert any("rebuttal" in issue for issue in item["issues"])

    raw = [_q("Registers remove these artifacts", tag="prior work",
              beyond_rebuttal="The rebuttal covered DINOv2 only; this asks about CLIP.")]
    item = questions.finalize(raw, CLAIMS, SOURCE, has_rebuttals=True)["items"][0]
    assert item["tag"] == "prior-work" and item["issues"] == []


def test_finalize_without_usable_questions_raises():
    with pytest.raises(ValueError, match="no usable questions"):
        questions.finalize([{"question": ""}, "not a dict"], CLAIMS, SOURCE)


def test_rendered_questions_survive_the_sanitizer():
    raw = [_q("Registers remove these artifacts — entirely.",
              beyond_rebuttal="The authors showed it for DINOv2 only.")]
    markdown = questions.finalize(raw, CLAIMS, SOURCE, has_rebuttals=True)["markdown"]

    html = str(render_markdown(markdown))

    assert "<ol>" in html and "<li>" in html
    assert "<blockquote>" in html
    assert "<strong>Why do registers help?</strong>" in html
    assert "<em>Mechanism</em> · targets C1" in html
    assert "<em>Beyond the rebuttal:</em>" in html
    assert "<h1" not in html and "<h2" not in html and "<h3" not in html and "<table" not in html


def test_claims_are_normalized_and_verified():
    claims = questions.normalize_claims([
        {"id": "c1", "claim": "First.", "quote": "Registers remove these artifacts",
         "assumptions": ["Norms measure artifacts.", {"text": "ImageNet suffices", "stated": True}]},
        {"id": "C1", "claim": "Duplicate id.", "quote": "nothing in the source at all here"},
        {"claim": ""},
    ])
    assert [c["id"] for c in claims] == ["C1", "C2"]
    assert claims[0]["assumptions"] == [{"text": "Norms measure artifacts.", "stated": False},
                                        {"text": "ImageNet suffices", "stated": True}]
    summary = questions.verify_claims(claims, questions.SourceIndex(SOURCE))
    assert summary == {"claims_total": 2, "claims_verified": 1, "claims_match_rate": 0.5}
    assert [c["quote_verified"] for c in claims] == [True, False]


def test_targeted_claims_are_spelled_out_next_to_their_ids():
    raw = [_q("Registers remove these artifacts", claim_ids=["C1", "C2"])]
    claims = [{"id": "C1", "claim": "Registers remove top_k *artifacts*.", "artifact": "Figure 1"},
              {"id": "C2", "claim": "Discovery improves.", "artifact": "none"}]

    markdown = questions.finalize(raw, claims, SOURCE)["markdown"]
    html = str(render_markdown(markdown))

    assert ("<em>Mechanism</em> · targets C1 (Figure 1): Registers remove top_k *artifacts*; "
            "C2 (asserted without direct evidence): Discovery improves</p>") in html


def test_rerender_keeps_drop_decisions_and_adds_claims():
    raw = [_q("Registers remove these artifacts — entirely."),
           _q("A sentence the model made up about registers.", question="Made up?")]
    items = questions.finalize(raw, CLAIMS, SOURCE)["items"]

    markdown = questions.rerender(items, CLAIMS)

    assert "targets C1 (Figure 1): Registers remove artifacts" in markdown
    assert "Made up?" not in markdown
    assert "could be matched verbatim" not in markdown


def test_cards_hide_dropped_and_spell_out_targets():
    items = [{"tag": "baseline", "claim_ids": ["C2"], "question": "Q1?", "quote": "q",
              "quote_verified": True, "dropped": False},
             {"tag": "mechanism", "claim_ids": [], "question": "Q2?", "quote": "q",
              "quote_verified": False, "dropped": True}]
    claims = [{"id": "C2", "claim": "It wins.", "artifact": "Fig. 1"}]
    view = questions.cards(items, claims)
    assert [c["question"] for c in view["cards"]] == ["Q1?"]
    card = view["cards"][0]
    assert card["number"] == 1 and card["tag_label"] == "Baseline"
    assert card["targets"] == "C2 (Fig. 1): It wins"  # plain text, no Markdown escapes
    assert view["flagged"] is False and view["hidden"] == 1


def test_cards_flag_every_question_when_no_quote_matched():
    items = [{"tag": "baseline", "question": "Q?", "quote": "q", "quote_verified": False}]
    view = questions.cards(items, [])
    assert view["flagged"] is True and view["cards"][0]["unverified"] is True
