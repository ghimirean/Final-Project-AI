"""Per-visitor folders for the web version (agents/web_session.py), and the
two pages using them when INTERVAI_WEB=1. Temp folders and fake devices only.
"""
import json
import os
import time

import pytest
from streamlit.testing.v1 import AppTest

import dashboard
import web_session as ws
from test_interview_ui import APP, BRIEF, answer_all, env  # noqa: F401


@pytest.fixture
def web(tmp_path, monkeypatch):
    """Web mode, with the sessions in a temp folder."""
    base = tmp_path / "sessions"
    monkeypatch.setenv("INTERVAI_WEB", "1")
    monkeypatch.setenv("INTERVAI_SESSIONS_DIR", str(base))
    return base


# ---------- the folders ----------

def test_web_mode_only_with_the_switch(monkeypatch):
    monkeypatch.delenv("INTERVAI_WEB", raising=False)
    assert not ws.is_web()
    monkeypatch.setenv("INTERVAI_WEB", "1")
    assert ws.is_web()


def test_each_visitor_gets_their_own_folders(web):
    alice, bob = {}, {}
    a, b = ws.session_dirs(alice), ws.session_dirs(bob)
    assert a["root"] != b["root"]
    for dirs in (a, b):
        assert os.path.isdir(dirs["output"]) and os.path.isdir(dirs["recordings"])
        assert os.path.dirname(dirs["root"]) == str(web)
    assert ws.session_dirs(alice) == a                      # the same visitor keeps their folder


def test_using_a_session_keeps_it_fresh(web):
    state = {}
    root = ws.session_dirs(state)["root"]
    os.utime(root, (time.time() - 10_000, time.time() - 10_000))
    ws.session_dirs(state)
    assert time.time() - os.path.getmtime(root) < 60


def test_old_sessions_are_swept_and_fresh_ones_kept(web):
    old, fresh = ws.session_dirs({}), ws.session_dirs({})
    hours_ago = time.time() - ws.SESSION_TTL_SECONDS - 60
    os.utime(old["root"], (hours_ago, hours_ago))
    (web / "not_a_session").mkdir()
    assert ws.sweep_old_sessions(str(web)) == [old["root"]]
    assert not os.path.exists(old["root"]) and os.path.exists(fresh["root"])
    assert (web / "not_a_session").exists()                 # only session_* folders are touched


def test_a_new_visitor_sweeps_abandoned_sessions(web):
    old = ws.session_dirs({})
    hours_ago = time.time() - ws.SESSION_TTL_SECONDS - 60
    os.utime(old["root"], (hours_ago, hours_ago))
    ws.session_dirs({})                                     # someone new opens the app
    assert not os.path.exists(old["root"])


def test_a_deleted_folder_is_replaced_by_a_new_one(web):
    state = {}
    first = ws.session_dirs(state)
    ws.delete_session(state)
    assert not os.path.exists(first["root"]) and ws.SESSION_KEY not in state
    assert ws.session_dirs(state)["root"] != first["root"]


def test_sweeping_a_missing_base_is_fine(tmp_path):
    assert ws.sweep_old_sessions(str(tmp_path / "nothing")) == []


# ---------- the dashboard ----------

def test_dashboard_runs_go_to_the_visitors_folder(web, monkeypatch):
    state = {}
    monkeypatch.setattr(dashboard.st, "session_state", state)
    seen = {}

    def prepare(path, location, out_dir, on_stage=None, **options):
        seen["out_dir"] = out_dir
        return {"ranked_jobs": []}
    dashboard.run_agents("cv.docx", b"fake", "", "offline", prepare=prepare)
    assert seen["out_dir"] == state[ws.SESSION_KEY]["output"]


def test_dashboard_still_uses_output_locally(monkeypatch, tmp_path):
    monkeypatch.delenv("INTERVAI_WEB", raising=False)
    monkeypatch.setenv("INTERVAI_OUTPUT_DIR", str(tmp_path / "out"))
    assert dashboard.output_dir() == str(tmp_path / "out")


# ---------- the interview page ----------

def visitor_with_brief(web):
    """A visitor whose dashboard step has written a brief into their own folder."""
    at = AppTest.from_file(APP, default_timeout=60).run()
    out = at.session_state[ws.SESSION_KEY]["output"]
    with open(os.path.join(out, "interview_brief.json"), "w", encoding="utf-8") as f:
        json.dump(BRIEF, f)
    return at.run(), out


def test_two_visitors_never_see_each_others_brief(env, web):
    alice, alice_out = visitor_with_brief(web)
    bob = AppTest.from_file(APP, default_timeout=60).run()
    assert any(b.label == "Start the interview" for b in alice.button)
    assert not any(b.label == "Start the interview" for b in bob.button)   # Bob has no brief
    assert any("no interview to start yet" in e.value for e in bob.error)
    assert bob.session_state[ws.SESSION_KEY]["root"] != alice.session_state[ws.SESSION_KEY]["root"]


def test_web_interview_never_keeps_recordings(env, web):
    at, out = visitor_with_brief(web)
    assert not [c for c in at.checkbox if c.key == "keep_choice"]          # no "keep" option on a server
    assert any("deleted right after" in i.value for i in at.info)
    assert any("Delete my data" in c.value for c in at.caption)


def test_web_results_land_in_the_visitors_folder_and_can_be_deleted(env, web):
    at, out = visitor_with_brief(web)
    next(b for b in at.button if b.label == "Start the interview").click().run()
    at = answer_all(at)
    assert not at.exception
    root = at.session_state[ws.SESSION_KEY]["root"]
    assert os.path.exists(os.path.join(out, "interview_results.json"))
    assert os.path.exists(os.path.join(out, "scorecard.json"))
    recordings = at.session_state[ws.SESSION_KEY]["recordings"]
    assert not any(f.endswith((".wav", ".avi")) for _, _, fs in os.walk(recordings) for f in fs)
    assert not os.listdir(env["out"])                                      # the shared folder is untouched
    next(b for b in at.button if b.label == "Delete my data").click().run()
    assert not os.path.exists(root)
