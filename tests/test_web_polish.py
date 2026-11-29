"""The web version as visitors see it (INTERVAI_WEB=1): no server paths on the
page, a clear page after "Delete my data", and a "choose a job first" page
without command-line instructions. Local wording must stay unchanged.
Temp folders, fake devices and a fake browser only.
"""
import base64
import json
import logging
import os

import pytest
import streamlit
from streamlit.testing.v1 import AppTest

import web_session as ws
from test_interview_ui import APP as INTERVIEW_APP, BRIEF, env  # noqa: F401
from test_interview_ui_browser import browser, open_page  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DASHBOARD_APP = os.path.join(ROOT, "dashboard.py")
SESSION_PATH = "/tmp/intervai_sessions/session_ab12/output/interview_brief.json"


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setenv("INTERVAI_WEB", "1")
    monkeypatch.setenv("INTERVAI_SESSIONS_DIR", str(tmp_path / "sessions"))
    return tmp_path / "sessions"


@pytest.fixture
def terminal_log():
    records = []

    class Keep(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())
    handler = Keep()
    ws.log.addHandler(handler)
    yield records
    ws.log.removeHandler(handler)


def page_text(at):
    parts = [e.value for kind in ("markdown", "caption", "error", "warning", "info", "success")
             for e in getattr(at, kind)]
    return "\n".join(parts)


# ---------- hiding paths ----------

@pytest.mark.parametrize("text, expected", [
    (f"No such file: '{SESSION_PATH}'", "No such file: '[server file]'"),
    ("speech: /private/var/x/rec/q1.webm: Invalid data", "speech: [server file] Invalid data"),
    ("in C:\\Users\\x\\output\\brief.json now", "in [server file] now"),
    ("see https://huggingface.co/spaces/x and http://localhost:8501/", None),     # URLs stay
    ("120-160 words per minute, 3/4 of answers, a lone / here", None),          # not paths
])
def test_hide_paths(text, expected):
    assert ws.hide_paths(text) == (text if expected is None else expected)


def test_shown_is_unchanged_locally(monkeypatch):
    monkeypatch.delenv("INTERVAI_WEB", raising=False)
    assert ws.shown(f"failed: {SESSION_PATH}") == f"failed: {SESSION_PATH}"


def test_shown_hides_paths_on_the_web_and_logs_them(web, terminal_log):
    assert ws.shown(f"failed: {SESSION_PATH}", "error") == "failed: [server file]"
    assert any(SESSION_PATH in r and "error" in r for r in terminal_log)


# ---------- the dashboard ----------

RESULT = {"title": "Junior Java Developer", "company": "Maplewood", "score": 88.0,
          "brief": SESSION_PATH, "trace": "/tmp/intervai_sessions/session_ab12/output/run_trace.json"}


def dashboard_with(**state):
    at = AppTest.from_file(DASHBOARD_APP, default_timeout=60)
    for key, value in state.items():
        at.session_state[key] = value
    return at.run()


def test_web_dashboard_result_shows_no_paths(web, terminal_log):
    at = dashboard_with(result=dict(RESULT))
    text = page_text(at)
    assert "Ready for the interview" in text
    assert "/tmp/" not in text and "Interview brief for Agent 4" not in text and "Run trace" not in text
    assert any(SESSION_PATH in r for r in terminal_log)                 # still in the terminal


def test_local_dashboard_result_still_shows_the_paths(monkeypatch):
    monkeypatch.delenv("INTERVAI_WEB", raising=False)
    text = page_text(dashboard_with(result=dict(RESULT)))
    assert f"Interview brief for Agent 4: `{SESSION_PATH}`" in text and "Run trace:" in text


def test_web_dashboard_error_shows_no_paths(web):
    at = dashboard_with(error=f"Agent 1: resume parser failed, so no jobs can be shown. "
                              f"(FileNotFoundError: no file '{SESSION_PATH}')")
    assert any("[server file]" in e.value and "/tmp/" not in e.value for e in at.error)


# ---------- the interview page ----------

def test_web_recording_problem_shows_no_paths(browser, monkeypatch):
    import browser_recorder
    # ffmpeg sometimes names the file in its error ("/.../q1.webm: Invalid data ..."): force that
    monkeypatch.setattr(browser_recorder, "to_wav", lambda src, dst: f"{src}: Invalid data found")
    monkeypatch.setattr(browser_recorder, "to_avi", lambda src, dst: f"{src}: Invalid data found")
    at = open_page()
    garbage = base64.b64encode(b"definitely not a video").decode()
    browser["send"](answer={"data": f"data:video/webm;base64,{garbage}", "mime": "video/webm"})
    at.run()
    problems = [c.value for c in at.caption if c.value.startswith(("Speech", "Video"))]
    assert problems == ["Speech (microphone): [server file] Invalid data found",
                        "Video (webcam): [server file] Invalid data found"]
