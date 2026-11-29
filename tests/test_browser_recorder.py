"""Tests for the browser recorder glue (agents/browser_recorder.py).

No camera, microphone or browser: the "browser recordings" are tiny test
files that ffmpeg generates (a test pattern and a tone), sent through the same
base64 payload the JavaScript component sends. ffmpeg comes from the system or
from the imageio-ffmpeg package (requirements.txt), so this runs in CI too.
"""
import base64
import os
import subprocess
import wave

import cv2
import pytest

import browser_recorder as br
import interview_speech
from interview_agent import IN_PROGRESS_MARKER, clean_abandoned_recordings


def make_media(path, video=True, audio=True, seconds=2):
    """A small real recording, like a browser's MediaRecorder output."""
    args = [br.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y"]
    if video:
        args += ["-f", "lavfi", "-i", f"testsrc=size=320x240:rate=15:duration={seconds}"]
    if audio:
        args += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}"]
    args += (["-c:v", "libvpx", "-b:v", "200k"] if video else []) + (["-c:a", "libopus"] if audio else [])
    subprocess.run(args + [str(path)], check=True, capture_output=True)
    return path


def payload(path, mime="video/webm;codecs=vp8,opus"):
    return {"data": base64.b64encode(path.read_bytes()).decode(), "mime": mime, "seconds": 2.0}


@pytest.fixture
def media_dir(tmp_path):
    folder = tmp_path / "media"
    folder.mkdir()
    return folder


@pytest.fixture
def rec(tmp_path):
    return str(tmp_path / "recordings" / "20261129-100000")


# ---------- decoding the browser's payload ----------

@pytest.mark.parametrize("bad, message", [
    (None, "no recording"),
    ({"mime": "video/webm"}, "no recording"),
    ({"data": "AAAA", "mime": "image/png"}, "unsupported recording type"),
    ({"data": "AAAA", "mime": ""}, "unsupported recording type"),
    ({"data": "not base64!!", "mime": "video/webm"}, "could not be decoded"),
    ({"data": "", "mime": "video/webm"}, "empty"),
])
def test_bad_payloads_are_refused(bad, message):
    with pytest.raises(br.BrowserRecordingError, match=message):
        br.decode_payload(bad)


def test_too_large_recording_is_refused(monkeypatch):
    monkeypatch.setattr(br, "MAX_RECORDING_BYTES", 10)
    with pytest.raises(br.BrowserRecordingError, match="too large"):
        br.decode_payload({"data": base64.b64encode(b"x" * 100).decode(), "mime": "video/webm"})


@pytest.mark.parametrize("mime, ext", [("video/webm;codecs=vp9,opus", "webm"), ("video/mp4", "mp4"),
                                       ("audio/ogg", "ogg"), ("VIDEO/WEBM", "webm")])
def test_mime_types_map_to_extensions(mime, ext):
    data, got = br.decode_payload({"data": base64.b64encode(b"abc").decode(), "mime": mime})
    assert data == b"abc" and got == ext


# ---------- converting into Agent 4's formats ----------

def test_browser_video_becomes_agent4_wav_and_avi(media_dir, rec):
    got = br.save_browser_answer(payload(make_media(media_dir / "a.webm")), rec, 1)
    assert got["errors"] == []
    assert got["audio"] == os.path.join(rec, "q1.wav") and got["video"] == os.path.join(rec, "q1.avi")
    assert sorted(got["created"]) == sorted([got["audio"], got["video"]])
    with wave.open(got["audio"]) as w:                           # what interview_speech reads directly
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
    assert len(interview_speech.load_audio(got["audio"])) > 16000      # about 2 s of samples, no Whisper
    video = cv2.VideoCapture(got["video"])                       # what interview_vision reads
    assert video.isOpened() and round(video.get(cv2.CAP_PROP_FPS)) == 15
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) >= 25
    video.release()
    assert not os.path.exists(os.path.join(rec, "q1.webm"))      # the browser's original is deleted
    assert os.path.exists(os.path.join(rec, IN_PROGRESS_MARKER))  # until the answers are analysed


def test_safari_mp4_works_too(media_dir, rec):
    src = media_dir / "a.mp4"
    subprocess.run([br.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(make_media(media_dir / "a.webm")), "-c:v", "mpeg4", "-c:a", "aac", str(src)],
                   check=True, capture_output=True)
    got = br.save_browser_answer(payload(src, "video/mp4"), rec, 2)
    assert got["errors"] == [] and got["audio"].endswith("q2.wav") and got["video"].endswith("q2.avi")


def test_audio_only_recording_skips_video(media_dir, rec):
    got = br.save_browser_answer(payload(make_media(media_dir / "a.webm", video=False), "audio/webm"), rec, 1)
    assert got["audio"] and got["video"] is None and got["errors"] == []


def test_video_without_sound_still_gives_the_video(media_dir, rec):
    got = br.save_browser_answer(payload(make_media(media_dir / "a.webm", audio=False), "video/webm"), rec, 1)
    assert got["video"] and got["audio"] is None
    assert any(e.startswith("speech: ") for e in got["errors"])


def test_broken_recording_is_reported_not_raised(rec):
    got = br.save_browser_answer({"data": base64.b64encode(b"not a video at all").decode(),
                                  "mime": "video/webm"}, rec, 1)
    assert got["audio"] is None and got["video"] is None
    assert [e.split(":")[0] for e in got["errors"]] == ["speech", "vision"]
    assert sorted(os.listdir(rec)) == [IN_PROGRESS_MARKER]       # nothing else left behind


def test_bad_payload_is_reported_like_a_failing_device(rec):
    got = br.save_browser_answer({"data": "", "mime": "video/webm"}, rec, 1)
    assert got == {"audio": None, "video": None, "created": [],
                   "errors": ["speech: the recording is empty", "vision: the recording is empty"]}


def test_no_ffmpeg_is_reported_not_raised(media_dir, rec, monkeypatch):
    data = payload(make_media(media_dir / "a.webm"))

    def none():
        raise br.BrowserRecordingError("ffmpeg is not installed")
    monkeypatch.setattr(br, "ffmpeg_exe", none)
    got = br.save_browser_answer(data, rec, 1)
    assert got["audio"] is None and "ffmpeg is not installed" in got["errors"][0]


# ---------- the audio-only fallback (st.audio_input) ----------

def test_audio_only_fallback_gives_speech_and_no_vision(media_dir, rec):
    wav = media_dir / "in.wav"
    subprocess.run([br.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "sine=frequency=300:sample_rate=44100:duration=2", str(wav)], check=True)
    got = br.save_audio_only(wav.read_bytes(), rec, 3)
    assert got["audio"].endswith("q3.wav") and got["video"] is None
    assert got["errors"] == ["vision: answered with audio only"]
    assert got["created"] == [got["audio"]]
    assert not os.path.exists(os.path.join(rec, "q3.upload"))


def test_empty_audio_fallback(rec):
    got = br.save_audio_only(b"", rec, 1, reason="camera not available")
    assert got["audio"] is None and got["errors"] == ["speech: the recording is empty",
                                                      "vision: camera not available"]


# ---------- crash safety ----------

def test_a_raw_browser_file_left_by_a_crash_is_cleaned_up_next_time(tmp_path):
    base = tmp_path / "recordings"
    folder = base / "20261129-090000"
    folder.mkdir(parents=True)
    (folder / IN_PROGRESS_MARKER).write_text("")
    (folder / "q1.webm").write_bytes(b"left over")              # the server died before converting
    assert clean_abandoned_recordings(str(base)) == [str(folder)]
    assert not folder.exists()


# ---------- the component wrapper ----------

def test_component_code_is_complete_and_fixed():
    assert "%(" not in br.JS and str(br.VIDEO_BITS_PER_SECOND) in br.JS
    assert "setTriggerValue('answer'" in br.JS and "setTriggerValue('error'" in br.JS
    assert "getUserMedia" in br.JS and "MediaRecorder" in br.JS


def test_record_in_browser_returns_the_answer_or_error(monkeypatch):
    class Result:
        answer = {"data": "AAAA", "mime": "video/webm"}
    calls = []

    def fake_component(**kwargs):
        calls.append(kwargs)
        return Result()
    monkeypatch.setattr(br, "_component", fake_component)
    got = br.record_in_browser("answer_2", max_seconds=90)
    assert got == {"answer": {"data": "AAAA", "mime": "video/webm"}, "error": None}
    assert calls[0]["key"] == "answer_2" and calls[0]["data"] == {"max_seconds": 90}
