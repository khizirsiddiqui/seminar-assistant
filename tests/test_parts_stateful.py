"""Stateful property test for on-request parts.

Hypothesis starts from a random on-disk guide (sections written or not, closing done
or not, old structured questions, paper text saved or not; paused, interrupted or
complete) and applies random actions: generate an available part, leave a part's job
"running" as a server restart would, resume, regenerate, clear, generate. After every
step it checks:

1. no output is requested from the LLM more than once between regenerations/clears;
2. the bookkeeping agrees with the files: ``section_done[i]`` is set exactly when
   section file ``i`` exists, ``completed_requests`` matches the flags, and a complete
   guide has its final record;
3. every missing part is offered exactly once, startable whenever nothing else runs,
   and the page shows one button per startable part;
4. generating whatever is offered (then Resume, if the guide is merely paused with
   nothing missing) always ends with a complete guide, with no repeated request.
"""

import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import (RuleBasedStateMachine, initialize, invariant,
                                 precondition, rule)

from app import llm, main, parts, storage
from tests.test_parts import _seed
from tests.test_prepare import _create_session, _make_client, _prepare_mocks

sm = main.sm
TITLES = ["Alpha", "Beta"]
GENERATION = {"short_briefing": "Brief.",
              "sections": [{"title": t, "content": f"{t} body."} for t in TITLES]}


def _wait(predicate, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("timed out waiting for background work")


class GuidePartsMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.tmp = Path(tempfile.mkdtemp(prefix="parts-sm-"))
        self.mp = pytest.MonkeyPatch()
        self.client = _make_client(self.tmp, self.mp)
        self.sid = _create_session(self.client)
        self.calls = _prepare_mocks(self.mp, generation=GENERATION)
        self.section_calls = []
        base_content = llm.generate_preparation_section_content

        def counting_content(paper, title, other_titles=None):
            self.section_calls.append(title)
            return base_content(paper, title, other_titles)

        self.mp.setattr(llm, "generate_preparation_section_content", counting_content)
        self.base = Counter()

    def teardown(self):
        sm.forget_session(self.sid)
        self.mp.undo()
        shutil.rmtree(self.tmp, ignore_errors=True)

    # --- helpers ------------------------------------------------------------------

    def requests(self) -> Counter:
        counts = Counter(f"section:{title}" for title in self.section_calls)
        counts.update({"titles": self.calls["generate"], "closing": len(self.calls["closing"]),
                       "plain": len(self.calls["plain"]), "claims": self.calls["claims"],
                       "critical": len(self.calls["critical"])})
        return counts

    def reset_counts(self):
        self.base = self.requests()

    def state(self) -> dict:
        return storage.load_generation_state(self.sid, 0) or {}

    def view(self) -> dict:
        return sm.parts_view(self.sid, 0)

    def startable(self) -> list[str]:
        return [key for key, item in self.view()["items"].items() if item["can_start"]]

    def idle(self) -> bool:
        return not sm.parts_active(self.sid, 0) and not sm.run_active(self.sid, 0)

    def wait_idle(self):
        _wait(self.idle)

    def status(self):
        return self.state().get("status")

    def interrupted(self):
        return bool(self.state().get("interrupted"))

    # --- initial guide ------------------------------------------------------------

    @initialize(written=st.sets(st.sampled_from([0, 1])), closing=st.booleans(),
                legacy=st.booleans(), paper_text=st.booleans(),
                mode=st.sampled_from(["paused", "interrupted", "complete"]))
    def seed(self, written, closing, legacy, paper_text, mode):
        if mode == "complete":
            written, closing = {0, 1}, True
        closing = closing or legacy
        _seed(self.sid, TITLES, written=written, closing=closing,
              status="complete" if mode == "complete" else "paused",
              interrupted=mode == "interrupted", paper_text=paper_text, legacy=legacy,
              record=mode == "complete")

    # --- actions ------------------------------------------------------------------

    @precondition(lambda self: bool(self.startable()))
    @rule(data=st.data())
    def generate_part(self, data):
        key = data.draw(st.sampled_from(self.startable()), label="part")
        r = self.client.post(f"/prepare/{self.sid}/0/parts/{key}", follow_redirects=False)
        assert r.status_code == 303, (key, r.status_code)
        self.wait_idle()

    @precondition(lambda self: bool(self.startable()))
    @rule(data=st.data())
    def crash_part(self, data):
        """A server restart while a part was running leaves its job record behind."""
        key = data.draw(st.sampled_from(self.startable()), label="crashed part")
        storage.save_job(self.sid, 0, key, {"status": "running"})
        item = self.view()["items"][key]
        assert item["status"] == "error" and item["can_start"], item

    @precondition(lambda self: self.status() == "paused")
    @rule()
    def resume(self):
        r = self.client.post(f"/prepare/{self.sid}/0/resume", follow_redirects=False)
        assert r.status_code == 303
        self.wait_idle()

    @precondition(lambda self: self.status() in ("complete", "error")
                  or (self.status() == "paused" and self.interrupted()))
    @rule()
    def regenerate(self):
        self.reset_counts()
        r = self.client.post(f"/prepare/{self.sid}/0/regenerate", data={"arxiv_query": ""},
                             follow_redirects=False)
        assert r.status_code == 303
        self.wait_idle()
        self.reset_counts()

    @precondition(lambda self: self.status() in ("complete", "error")
                  or (self.status() == "paused" and self.interrupted()))
    @rule()
    def clear(self):
        r = self.client.post(f"/prepare/{self.sid}/0/clear", follow_redirects=False)
        assert r.status_code == 303
        self.reset_counts()

    @precondition(lambda self: not self.state())
    @rule()
    def generate(self):
        r = self.client.post(f"/prepare/{self.sid}/0/generate", data={"arxiv_query": ""},
                             follow_redirects=False)
        assert r.status_code == 303
        self.wait_idle()
        self.reset_counts()

    @rule()
    def finish_everything(self):
        """Generating what is offered, then Resume if the guide is merely paused with
        nothing missing, always ends with a complete guide."""
        if not self.state():
            return
        for _ in range(6):
            keys = [k for k in self.startable() if k != "critical"]
            if not keys:
                break
            for key in keys:
                r = self.client.post(f"/prepare/{self.sid}/0/parts/{key}",
                                     follow_redirects=False)
                assert r.status_code == 303, (key, r.status_code, r.text[-300:])
            self.wait_idle()
        if self.status() == "paused":
            assert self.client.post(f"/prepare/{self.sid}/0/resume",
                                    follow_redirects=False).status_code == 303
            self.wait_idle()
        assert self.status() == "complete", self.state()
        assert storage.load_preparation(self.sid, 0) is not None
        missing = [p.key for p in parts.missing_parts(parts.Snapshot.load(self.sid, 0))]
        assert missing in ([], ["critical"]), missing

    # --- invariants ---------------------------------------------------------------

    @invariant()
    def each_output_requested_at_most_once(self):
        repeated = {key: n for key, n in (self.requests() - self.base).items() if n > 1}
        assert not repeated, repeated

    @invariant()
    def bookkeeping_matches_the_files(self):
        state = self.state()
        titles = state.get("section_titles") or []
        if not titles or not self.idle():
            return
        files = storage.load_indexed_sections(self.sid, 0)
        expected = [i in files for i in range(len(titles) + len(llm.FIXED_SECTION_TITLES))]
        done = list(state.get("section_done") or [])
        assert done == expected, (done, sorted(files))
        assert state.get("completed_requests") == sm.completed_requests(done, len(titles)), state
        if state.get("status") == "complete":
            assert all(done) and storage.load_preparation(self.sid, 0) is not None

    @invariant()
    def every_missing_part_is_offered_once(self):
        snap = parts.Snapshot.load(self.sid, 0)
        missing = [p.key for p in parts.missing_parts(snap)]
        assert len(missing) == len(set(missing))
        view = self.view()
        assert list(view["items"]) == missing
        if self.idle() and snap.inputs_rebuildable and self.status() != "running":
            assert all(item["can_start"] for item in view["items"].values()), view
        page = self.client.get(f"/prepare/{self.sid}/0").text
        startable = [key for key, item in view["items"].items() if item["can_start"]]
        assert page.count(f'action="/prepare/{self.sid}/0/parts/') == len(startable)
        for key in startable:
            assert f'action="/prepare/{self.sid}/0/parts/{key}"' in page


GuidePartsMachine.TestCase.settings = settings(
    max_examples=40, stateful_step_count=8, deadline=None, database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])
TestGuideParts = GuidePartsMachine.TestCase
