"""Recordings of a crashed or abandoned interview are deleted when the next one
starts (agents/interview_agent.py: the in-progress marker and
clean_abandoned_recordings; used by run_interview, AnswerRecorder and interview_ui.py).

Fake devices and analysers from tests/test_interview_agent.py, temp folders only.
"""
import json
import os

import pytest

import interview_agent
from interview_agent import (IN_PROGRESS_MARKER, clean_abandoned_recordings, mark_recording_finished,
                             mark_recording_started, run_interview)
from interview_recorder import AnswerRecorder
from test_interview_agent import brief, devices, enter_log, quick_device_check  # noqa: F401


def abandoned(base, name="20261128-090000", files=("q1.wav", "q1.avi", "q2.wav")):
    """A folder like one a crashed interview leaves: recordings + the marker."""
    folder = base / name
    mark_recording_started(str(folder))
    for f in files:
        (folder / f).write_bytes(b"left over")
    return folder


def kept(base, name="20261127-150000"):
    """A folder kept on purpose: recordings, no marker."""
    folder = base / name
    folder.mkdir(parents=True)
    (folder / "q1.wav").write_bytes(b"kept")
    return folder


# ---------- the helpers ----------

def test_recording_marks_the_folder_until_the_answers_are_analysed(tmp_path, devices):
    rec = tmp_path / "rec" / "20261128-100000"
    recorder = AnswerRecorder(1, str(rec))
    recorder.start()
    assert (rec / IN_PROGRESS_MARKER).exists()
    recorder.stop()
    assert (rec / IN_PROGRESS_MARKER).exists()          # still there: not analysed yet
    mark_recording_finished(str(rec))
    assert not (rec / IN_PROGRESS_MARKER).exists()


def test_abandoned_recordings_are_deleted(tmp_path):
    base = tmp_path / "recordings"
    folder = abandoned(base)
    assert clean_abandoned_recordings(str(base)) == [str(folder)]
    assert not folder.exists()


def test_kept_recordings_are_never_touched(tmp_path):
    base = tmp_path / "recordings"
    keep = kept(base)
    abandoned(base)
    clean_abandoned_recordings(str(base))
    assert (keep / "q1.wav").read_bytes() == b"kept"


def test_the_interview_that_is_starting_is_skipped(tmp_path):
    base = tmp_path / "recordings"
    current = abandoned(base, "20261128-110000")
    assert clean_abandoned_recordings(str(base), current=str(current)) == []
    assert (current / "q1.wav").exists()


def test_only_recording_files_are_deleted(tmp_path):
    base = tmp_path / "recordings"
    folder = abandoned(base, files=("q1.wav", "notes.txt"))
    clean_abandoned_recordings(str(base))
    assert sorted(os.listdir(folder)) == ["notes.txt"]  # anything else stays, and so does the folder


def test_a_missing_recordings_folder_is_fine(tmp_path):
    assert clean_abandoned_recordings(str(tmp_path / "never-created")) == []


# ---------- a crash, then the next interview ----------

def test_a_crashed_analysis_leaves_its_recordings_until_the_next_run(brief, tmp_path, devices, monkeypatch):
    base = tmp_path / "recordings"
    first = base / "20261128-120000"
    real_analyze_audio = interview_agent.interview_speech.analyze_audio

    def whisper_crashes(path):
        raise RuntimeError("segfault-like crash")       # not a SpeechError: the run stops here
    monkeypatch.setattr(interview_agent.interview_speech, "analyze_audio", whisper_crashes)
    with pytest.raises(RuntimeError):
        run_interview(brief, recordings_dir=str(first), wait_for_enter=enter_log()[1], say=lambda *a: None)
    assert (first / IN_PROGRESS_MARKER).exists() and any(f.endswith(".wav") for f in os.listdir(first))

    monkeypatch.setattr(interview_agent.interview_speech, "analyze_audio", real_analyze_audio)
    second = base / "20261128-121500"
    run_interview(brief, recordings_dir=str(second), wait_for_enter=enter_log()[1], say=lambda *a: None)
    assert not first.exists()                           # cleaned when the next interview started
    assert not second.exists()                          # and this one deleted after its analysis


def test_kept_interview_loses_its_marker_and_survives_the_next_run(brief, tmp_path, devices):
    base = tmp_path / "recordings"
    first = base / "20261128-130000"
    run_interview(brief, recordings_dir=str(first), wait_for_enter=enter_log()[1], say=lambda *a: None,
                  keep_recordings=True)
    assert not (first / IN_PROGRESS_MARKER).exists() and os.listdir(first)
    run_interview(brief, recordings_dir=str(base / "20261128-131500"), wait_for_enter=enter_log()[1],
                  say=lambda *a: None)
    assert os.listdir(first)                            # kept on purpose: still there


def test_the_interview_page_cleans_up_when_an_interview_starts(tmp_path, monkeypatch):
    from test_interview_ui import BRIEF, new_app
    out, rec = tmp_path / "output", tmp_path / "recordings"
    out.mkdir()
    monkeypatch.setenv("INTERVAI_OUTPUT_DIR", str(out))
    monkeypatch.setenv("INTERVAI_RECORDINGS_DIR", str(rec))
    (out / "interview_brief.json").write_text(json.dumps(BRIEF), encoding="utf-8")
    left = abandoned(rec, "20261128-140000")            # e.g. the browser tab was closed mid-interview
    keep = kept(rec)
    at = new_app()
    next(b for b in at.button if b.label == "Start the interview").click().run()
    assert not left.exists() and keep.exists()
