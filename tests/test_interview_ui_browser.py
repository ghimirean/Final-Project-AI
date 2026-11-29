"""The web interview page (INTERVAI_WEB=1) recording in the visitor's browser.

No browser, camera or microphone: browser_recorder.record_in_browser is
replaced by a fake that "sends" a small real WebM recording (made by ffmpeg)
when a test says so, exactly like the JavaScript component does after Stop.
The conversion is real (ffmpeg); Whisper and MediaPipe are the fakes of
tests/test_interview_ui.py. Temp folders only.
"""
import json
import os

import pytest
import streamlit
from streamlit.testing.v1 import AppTest

import browser_recorder
import web_session as ws
from test_browser_recorder import make_media, payload
from test_interview_ui import APP, BRIEF, env  # noqa: F401


@pytest.fixture
def browser(env, tmp_path, monkeypatch):
    """Web mode + a fake browser. browser["send"]() queues one recording (or an error)."""
    monkeypatch.setenv("INTERVAI_WEB", "1")
    monkeypatch.setenv("INTERVAI_SESSIONS_DIR", str(tmp_path / "sessions"))
    media = tmp_path / "media"
    media.mkdir()
    recording = payload(make_media(media / "answer.webm"))
    queue, mounted = [], []

    def record_in_browser(key, max_seconds=120):
        mounted.append(key)
        return queue.pop(0) if queue else {"answer": None, "error": None}
    monkeypatch.setattr(browser_recorder, "record_in_browser", record_in_browser)

    def send(answer=recording, error=None):
        queue.append({"answer": answer, "error": error})
    return {"send": send, "mounted": mounted, "env": env}


def open_page():
    """A visitor with a brief in their own folder, on the interview start page."""
    at = AppTest.from_file(APP, default_timeout=60).run()
    out = at.session_state[ws.SESSION_KEY]["output"]
    with open(os.path.join(out, "interview_brief.json"), "w", encoding="utf-8") as f:
        json.dump(BRIEF, f)
    at.run()
    next(b for b in at.button if b.label == "Start the interview").click().run()
    return at


def button(at, label):
    return next(b for b in at.button if b.label == label)


def answer_all_in_browser(at, browser):
    total = len(at.session_state["interview"]["questions"])
    for i in range(total):
        browser["send"]()
        at.run()                                     # the rerun the component's Stop causes
        button(at, "Finish" if i == total - 1 else "Next question").click().run()
    return at


def test_web_page_records_in_the_browser_not_on_the_server(browser):
    at = open_page()
    assert browser["mounted"][-1] == "answer_1"                  # the browser recorder, per question
    labels = [b.label for b in at.button]
    assert "Start answering" not in labels and "Stop" not in labels   # no server-side recording
    assert button(at, "Next question").disabled                  # nothing recorded yet


def test_a_browser_recording_becomes_an_answer(browser):
    at = open_page()
    browser["send"]()
    at.run()
    assert not at.exception
    assert any(s.value == "Answer recorded." for s in at.success)
    assert not button(at, "Next question").disabled
    got = at.session_state["answers"][0]
    assert got["audio"].endswith("q1.wav") and got["video"].endswith("q1.avi") and got["errors"] == []


def test_full_web_interview_with_scorecard_and_nothing_left_behind(browser):
    at = answer_all_in_browser(open_page(), browser)
    assert not at.exception
    total = len(at.session_state["interview"]["questions"])
    assert any(s.value == f"Analysed {total} of {total} answers." for s in at.success)
    assert at.subheader[-1].value == "Your scorecard"
    dirs = at.session_state[ws.SESSION_KEY]
    assert os.path.exists(os.path.join(dirs["output"], "scorecard.json"))
    left = [f for _, _, files in os.walk(dirs["recordings"]) for f in files]
    assert left == []                                            # wav, avi and the browser's webm: all deleted
    assert any(c.value == "Recordings deleted." for c in at.caption)
    button(at, "Delete my data").click().run()
    assert not os.path.exists(dirs["root"])


def test_a_broken_browser_recording_is_reported(browser):
    at = open_page()
    browser["send"](answer={"data": "", "mime": "video/webm"})
    at.run()
    assert any("Nothing could be recorded" in e.value for e in at.error)
    assert any("Speech (microphone): the browser sent an empty recording (0 bytes)" in c.value
               for c in at.caption)


def test_camera_refused_offers_audio_only(browser, monkeypatch):
    class FakeAudio:
        def getvalue(self):
            media = browser["env"]["out"].parent / "media" / "answer.webm"
            return media.read_bytes()
    monkeypatch.setattr(streamlit, "audio_input", lambda *a, **k: FakeAudio())
    at = open_page()
    browser["send"](answer=None, error="Camera or microphone not available: NotAllowedError.")
    at.run()
    assert any("NotAllowedError" in w.value and "audio only" in w.value for w in at.warning)
    button(at, "Use this audio answer").click().run()
    got = at.session_state["answers"][0]
    assert got["audio"].endswith("q1.wav") and got["video"] is None
    assert got["errors"] == ["vision: answered with audio only (no camera)"]
    assert any("answered with audio only" in c.value for c in at.caption)
