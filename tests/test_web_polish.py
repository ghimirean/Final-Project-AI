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
    ("see https://example.trycloudflare.com/x and http://localhost:8501/", None),  # URLs stay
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


# ---------- "no interview yet" on the web ----------

def test_web_no_brief_says_choose_a_job_with_a_button(web, terminal_log):
    at = AppTest.from_file(INTERVIEW_APP, default_timeout=60).run()
    assert [i.value for i in at.info] == ["There is no interview to start yet. Choose a job on the "
                                          "dashboard first."]
    assert not at.error
    text = page_text(at)
    for cli in ("streamlit run", "orchestrator", "reload this page", ".json", "/"):
        assert cli not in text, cli
    assert [b.label for b in at.button] == ["Go to the dashboard"]
    assert any("no usable interview brief" in r for r in terminal_log)


def test_local_no_brief_wording_is_unchanged(env, monkeypatch):
    monkeypatch.delenv("INTERVAI_WEB", raising=False)
    at = AppTest.from_file(INTERVIEW_APP, default_timeout=60).run()
    error = at.error[0].value
    assert error.startswith("There is no interview to start yet.")
    assert "`streamlit run dashboard.py`" in error and "run the orchestrator" in error
    assert not [b for b in at.button if b.label == "Go to the dashboard"]


def test_go_to_the_dashboard_button_opens_the_dashboard(web, monkeypatch):
    opened = []
    monkeypatch.setattr(streamlit, "switch_page", lambda page: opened.append(page))
    at = AppTest.from_file(INTERVIEW_APP, default_timeout=60).run()
    next(b for b in at.button if b.label == "Go to the dashboard").click().run()
    assert opened == ["dashboard.py"]


# ---------- after "Delete my data" ----------

def finished_web_interview(browser):
    from test_interview_ui_browser import answer_all_in_browser
    return answer_all_in_browser(open_page(), browser)


def test_delete_my_data_shows_deleted_and_a_new_interview_button(browser):
    at = finished_web_interview(browser)
    root = at.session_state[ws.SESSION_KEY]["root"]
    next(b for b in at.button if b.label == "Delete my data").click().run()
    assert not os.path.exists(root)
    assert [s.value for s in at.success] == ["Your data has been deleted."]
    assert not at.error                                         # not the "no interview brief" error
    assert "no interview to start yet" not in page_text(at).lower()
    assert [b.label for b in at.button] == ["Start a new interview"]
    at.run()                                                    # still the same page on a rerun
    assert [s.value for s in at.success] == ["Your data has been deleted."]


def test_start_a_new_interview_goes_to_the_dashboard(browser, monkeypatch):
    opened = []
    monkeypatch.setattr(streamlit, "switch_page", lambda page: opened.append(page))
    at = finished_web_interview(browser)
    next(b for b in at.button if b.label == "Delete my data").click().run()
    next(b for b in at.button if b.label == "Start a new interview").click().run()
    assert opened == ["dashboard.py"]


def test_a_new_brief_after_deleting_starts_a_normal_interview(browser):
    at = finished_web_interview(browser)
    next(b for b in at.button if b.label == "Delete my data").click().run()
    at.run()                                                    # the next page run makes a new folder
    out = at.session_state[ws.SESSION_KEY]["output"]
    with open(os.path.join(out, "interview_brief.json"), "w", encoding="utf-8") as f:
        json.dump(BRIEF, f)                                     # the dashboard wrote a new brief
    at.run()
    assert any(b.label == "Start the interview" for b in at.button)
    assert "data_deleted" not in at.session_state


def test_dashboard_delete_message(web):
    at = dashboard_with(deleted_note=True)
    assert any(s.value.startswith("Your data has been deleted.") for s in at.success)
