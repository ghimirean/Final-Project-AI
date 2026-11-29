"""Records interview answers in the VISITOR'S browser (for the web version).

On a web server the microphone and webcam must be the visitor's, not the
server's, so the interview page uses this instead of interview_recorder.py
(which records on the computer running Python and stays for the terminal).

How it works:
  1. record_in_browser() mounts a small Streamlit component (st.components.v2:
     inline HTML + JavaScript, no npm build). In the browser it asks for the
     camera and microphone, records with MediaRecorder (Start / Stop, at most
     120 s, about 0.5 Mbit/s video), and sends the recording to Python as
     base64 when the visitor clicks Stop.
  2. save_browser_answer() writes it to this interview's recordings folder and
     converts it with ffmpeg into what Agent 4 already reads:
        q<n>.wav  16 kHz mono 16-bit (interview_speech reads WAV directly)
        q<n>.avi  MJPEG, 15 fps      (like interview_vision.record_video writes)
     and deletes the browser's original file (WebM, or MP4 on Safari).
  3. If the camera can't be used, save_audio_only() takes an st.audio_input
     recording instead: speech is analysed, vision is "not measured".

The result has the same shape as AnswerRecorder.stop(): {"audio", "video",
"errors"} with "speech: ..." / "vision: ..." errors, plus "created" (the files
written, the only ones the delete-after-analysis policy may delete).

ffmpeg: the system's ffmpeg if it is on the PATH (the Docker image installs
it), otherwise the one bundled with the imageio-ffmpeg package.
"""
import base64
import binascii
import logging
import os
import shutil
import subprocess

from interview_agent import MAX_ANSWER_SECONDS, mark_recording_started
from interview_vision import RECORD_FPS

FFMPEG_TIMEOUT_SECONDS = 180
MAX_RECORDING_BYTES = 80 * 1024 * 1024     # a 120 s answer is about 5-10 MB; anything far bigger is refused
VIDEO_BITS_PER_SECOND = 500_000
AUDIO_BITS_PER_SECOND = 64_000

# What the browser may send, and the file extension it is saved with
EXTENSIONS = {"video/webm": "webm", "video/mp4": "mp4", "video/quicktime": "mov",
              "audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "m4a",
              "audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav"}


class BrowserRecordingError(Exception):
    """The recording can't be used at all (bad data, no ffmpeg)."""


# Diagnostics go to the terminal (stderr), never to the page: the size, type and first
# bytes of every recording, and ffmpeg's full error output when a conversion fails.
log = logging.getLogger("intervai.browser_recorder")
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [browser recorder] %(levelname)s %(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def container_of(data):
    """What the first bytes say the file is (WebM/Matroska, MP4, WAV, Ogg) or 'unknown'."""
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "webm/matroska"
    if data[4:8] == b"ftyp":
        return "mp4"
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if data[:4] == b"OggS":
        return "ogg"
    return "unknown"


# ---------- ffmpeg ----------

def ffmpeg_exe():
    """Path of an ffmpeg executable: the system one, else imageio-ffmpeg's."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise BrowserRecordingError("ffmpeg is not installed (install ffmpeg, or pip install imageio-ffmpeg)") \
            from None


def _run_ffmpeg(args):
    """Runs ffmpeg; returns None on success or a short error message."""
    try:
        done = subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *args],
                              capture_output=True, text=True, timeout=FFMPEG_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        return "ffmpeg took too long"
    except OSError as e:
        return f"ffmpeg could not run ({type(e).__name__})"
    if done.returncode != 0:
        log.warning("ffmpeg failed (exit code %s) for %s:\n%s", done.returncode, " ".join(args),
                    (done.stderr or "").strip() or "(no output)")
        lines = [line for line in (done.stderr or "").strip().splitlines() if line.strip()]
        return lines[-1][:200] if lines else f"ffmpeg failed (exit code {done.returncode})"
    return None


def to_wav(source, wav_path):
    """Any audio/video file -> 16 kHz mono 16-bit WAV. Returns an error or None."""
    error = _run_ffmpeg(["-i", source, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav_path])
    if error is None and not os.path.getsize(wav_path) > 44:          # a WAV header and no sound
        error = "the recording has no sound"
    return error


def to_avi(source, avi_path):
    """Video file -> MJPEG AVI at RECORD_FPS, the format interview_vision reads. Error or None."""
    error = _run_ffmpeg(["-i", source, "-an", "-r", str(RECORD_FPS), "-c:v", "mjpeg", "-q:v", "5", avi_path])
    if error and "does not contain any stream" in error:
        error = "the recording has no video"
    return error


# ---------- browser data -> files ----------

BASE64_MARKER = ";base64,"


def base64_part(text):
    """The base64 data in what the browser sent. The component sends the browser's data
    URL as it is ("data:video/webm;codecs=vp8,opus;base64,GkXf..."). It must be cut at
    ";base64,", never at the first comma: Chrome's mime type has a comma in it
    ("codecs=vp8,opus"), and cutting there left "opus;base64,..." (the bug fixed here).
    A plain base64 string (no prefix) is also accepted."""
    at = text.find(BASE64_MARKER)
    if at >= 0:
        return text[at + len(BASE64_MARKER):]
    if text.startswith("data:"):
        raise BrowserRecordingError("the browser's recording was not base64-encoded")
    return text


def decode_payload(payload):
    """The component's {"data": data URL or base64, "mime": ..., "seconds": ..., "size": ...}
    -> (bytes, extension). Raises BrowserRecordingError, saying what is wrong, for
    anything that isn't a usable recording."""
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), str):
        raise BrowserRecordingError("the browser sent no recording")
    raw_mime = str(payload.get("mime") or "")
    if not raw_mime and payload["data"].startswith("data:"):
        raw_mime = payload["data"][5:].split(BASE64_MARKER)[0]           # the data URL's own type
    mime = raw_mime.split(";")[0].strip().lower()
    text = payload["data"]
    log.info("recording received: mime=%r, browser blob size=%s bytes, %d characters, starts with %r",
             raw_mime, payload.get("size"), len(text), text[:60])
    if mime not in EXTENSIONS:
        raise BrowserRecordingError(f"the browser recorded an unsupported type ({mime or 'unknown'}); "
                                    "use a recent Chrome, Edge, Firefox or Safari")
    text = base64_part(text)
    if len(text) > MAX_RECORDING_BYTES * 4 // 3 + 4:
        raise BrowserRecordingError(f"the recording is too large (over {MAX_RECORDING_BYTES // 2**20} MB)")
    try:
        data = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as e:
        log.warning("recording is not valid base64 (%s); it starts with %r", e, text[:60])
        raise BrowserRecordingError("the browser's recording arrived damaged (not valid base64 data)") \
            from None
    if not data:
        raise BrowserRecordingError("the browser sent an empty recording (0 bytes)")
    if isinstance(payload.get("size"), int) and payload["size"] != len(data):
        log.warning("recording size mismatch: the browser had %d bytes, %d arrived", payload["size"], len(data))
    log.info("recording decoded: %d bytes, first bytes %s (%s)", len(data), data[:16].hex(" "),
             container_of(data))
    if container_of(data) == "unknown":
        log.warning("the recording does not start like a WebM, MP4, WAV or Ogg file")
    return data, EXTENSIONS[mime]


def _convert(source, recordings_dir, number, want_video):
    """source -> q<n>.wav (+ q<n>.avi); the source is always deleted afterwards."""
    got = {"audio": None, "video": None, "errors": [], "created": []}
    wav = os.path.join(recordings_dir, f"q{number}.wav")
    avi = os.path.join(recordings_dir, f"q{number}.avi")
    try:
        error = to_wav(source, wav)
        if error:
            got["errors"].append(f"speech: {error}")
        else:
            got["audio"] = wav
        if want_video:
            error = to_avi(source, avi)
            if error:
                got["errors"].append(f"vision: {error}")
            else:
                got["video"] = avi
    finally:
        try:
            os.remove(source)                      # the browser's original is never kept
        except OSError:
            pass
    # every file written counts, also a broken one, so the deletion policy removes it
    got["created"] = [p for p in (wav, avi) if os.path.exists(p)]
    return got


def save_browser_answer(payload, recordings_dir, number):
    """A recording from the browser component -> Agent 4's answer files.
    Bad data is reported as errors (never raised), like a failing device."""
    mark_recording_started(recordings_dir)          # cleaned up at the next start if never analysed
    try:
        data, ext = decode_payload(payload)
        ffmpeg_exe()
    except BrowserRecordingError as e:
        return {"audio": None, "video": None, "errors": [f"speech: {e}", f"vision: {e}"], "created": []}
    source = os.path.join(recordings_dir, f"q{number}.{ext}")
    with open(source, "wb") as f:
        f.write(data)
    return _convert(source, recordings_dir, number, want_video=ext not in ("ogg", "m4a", "wav")
                    and not str(payload.get("mime", "")).startswith("audio/"))


def save_audio_only(data, recordings_dir, number, reason="answered with audio only"):
    """An st.audio_input recording (bytes) -> q<n>.wav; vision is not measured."""
    mark_recording_started(recordings_dir)
    if not data:
        return {"audio": None, "video": None, "errors": ["speech: the recording is empty",
                                                         f"vision: {reason}"], "created": []}
    try:
        ffmpeg_exe()
    except BrowserRecordingError as e:
        return {"audio": None, "video": None, "errors": [f"speech: {e}", f"vision: {reason}"], "created": []}
    source = os.path.join(recordings_dir, f"q{number}.upload")
    with open(source, "wb") as f:
        f.write(data)
    got = _convert(source, recordings_dir, number, want_video=False)
    got["errors"].append(f"vision: {reason}")
    return got


# ---------- the browser component ----------

HTML = """
<div class="ivr">
  <video class="ivr-preview" autoplay muted playsinline></video>
  <div class="ivr-row">
    <button class="ivr-start" type="button">Start answering</button>
    <button class="ivr-stop" type="button" disabled>Stop</button>
    <span class="ivr-status">Click <b>Start answering</b> and allow the camera and microphone.</span>
  </div>
</div>
"""

CSS = """
.ivr { font-family: inherit; }
.ivr-preview { width: 100%; max-width: 420px; border-radius: 8px; background: #111; display: none; }
.ivr-row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-top: 8px; }
.ivr button { padding: 6px 14px; border-radius: 8px; border: 1px solid var(--st-primary-color, #ff4b4b);
              background: var(--st-primary-color, #ff4b4b); color: #fff; cursor: pointer; font: inherit; }
.ivr button.ivr-stop { background: transparent; color: var(--st-text-color, inherit); }
.ivr button:disabled { opacity: 0.4; cursor: default; }
.ivr-status { color: var(--st-text-color, inherit); opacity: 0.85; }
"""

# Trusted, fixed code: nothing from the job posting or the visitor is put into the HTML.
JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  const root = parentElement.querySelector('.ivr');
  if (!root || root.dataset.ready === '1') { return; }      // set up once per mounted recorder
  root.dataset.ready = '1';
  const maxSeconds = (data && data.max_seconds) || 120;
  const preview = root.querySelector('.ivr-preview');
  const startBtn = root.querySelector('.ivr-start');
  const stopBtn = root.querySelector('.ivr-stop');
  const status = root.querySelector('.ivr-status');
  let stream = null, recorder = null, chunks = [], timer = null, started = 0;

  const say = (text) => { status.textContent = text; };
  const stopTracks = () => { if (stream) { stream.getTracks().forEach((t) => t.stop()); } stream = null;
                             preview.srcObject = null; preview.style.display = 'none'; };
  const pickType = () => {
    const types = ['video/webm;codecs=vp8,opus', 'video/webm', 'video/mp4'];
    return types.find((t) => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || '';
  };
  const fail = (text) => { stopTracks(); startBtn.disabled = false; stopBtn.disabled = true;
                           say(text); setTriggerValue('error', text); };

  startBtn.onclick = async () => {
    if (!navigator.mediaDevices || !window.MediaRecorder) {
      fail('This browser cannot record (use a recent Chrome, Edge, Firefox or Safari over https).');
      return;
    }
    startBtn.disabled = true;
    say('Waiting for camera and microphone permission...');
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } }, audio: true });
    } catch (e) {
      fail('Camera or microphone not available: ' + (e && e.name ? e.name : 'error') + '.');
      return;
    }
    preview.srcObject = stream; preview.style.display = 'block';
    const mimeType = pickType();
    try {
      recorder = new MediaRecorder(stream, Object.assign(
        { videoBitsPerSecond: %(video_bps)d, audioBitsPerSecond: %(audio_bps)d }, mimeType ? { mimeType } : {}));
    } catch (e) {
      fail('Recording is not supported here: ' + (e && e.name ? e.name : 'error') + '.');
      return;
    }
    chunks = [];
    recorder.ondataavailable = (e) => { if (e.data && e.data.size) { chunks.push(e.data); } };
    recorder.onstop = () => {
      clearInterval(timer);
      const seconds = (Date.now() - started) / 1000;
      stopTracks();
      const blob = new Blob(chunks, { type: recorder.mimeType || mimeType || 'video/webm' });
      if (!blob.size) {
        fail('The browser recorded nothing (0 bytes). Close other apps using the camera, then try again.');
        return;
      }
      say('Sending your answer (' + Math.round(blob.size / 1024) + ' KB)...');
      const reader = new FileReader();
      reader.onerror = () => fail('The browser could not read its own recording. Please try again.');
      reader.onload = () => {
        // The WHOLE data URL ("data:video/webm;codecs=vp8,opus;base64,..."): Python cuts it at
        // ";base64,". Never cut at the first comma: the mime type itself can contain one.
        setTriggerValue('answer', { data: String(reader.result || ''), mime: blob.type,
                                    seconds: seconds, size: blob.size });
      };
      reader.readAsDataURL(blob);
    };
    recorder.start(1000);
    started = Date.now();
    stopBtn.disabled = false;
    timer = setInterval(() => {
      const s = Math.floor((Date.now() - started) / 1000);
      say('Recording: ' + s + ' s of ' + maxSeconds + ' s. Answer out loud, then click Stop.');
      if (s >= maxSeconds && recorder.state === 'recording') { recorder.stop(); stopBtn.disabled = true; }
    }, 500);
    say('Recording... Answer out loud, then click Stop.');
  };
  stopBtn.onclick = () => {
    stopBtn.disabled = true;
    if (recorder && recorder.state === 'recording') { recorder.stop(); }
  };
  return () => { clearInterval(timer); if (recorder && recorder.state === 'recording') { recorder.stop(); }
                 stopTracks(); };
}
""" % {"video_bps": VIDEO_BITS_PER_SECOND, "audio_bps": AUDIO_BITS_PER_SECOND}

_component = None


def _recorder_component():
    """Registered once per process (re-registering logs a warning)."""
    global _component
    if _component is None:
        import streamlit as st
        _component = st.components.v2.component("intervai_answer_recorder", html=HTML, css=CSS, js=JS)
    return _component


def record_in_browser(key, max_seconds=MAX_ANSWER_SECONDS):
    """Mounts the recorder. Returns {"answer": payload or None, "error": text or None}:
    a payload arrives on the rerun right after the visitor clicks Stop."""
    result = _recorder_component()(key=key, data={"max_seconds": int(max_seconds)},
                                   on_answer_change=lambda: None, on_error_change=lambda: None)
    return {"answer": getattr(result, "answer", None), "error": getattr(result, "error", None)}
