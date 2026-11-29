"""Per-visitor folders for the web version (INTERVAI_WEB=1).

On a server several people can use INTERVAI at the same time, so they must
never share output/ or recordings/. In web mode every browser session gets its
own temporary folder:

    <sessions base>/session_<random>/
        output/        resume run files, interview_brief.json, interview_results.json, scorecard.json
        recordings/    the interview recordings (deleted right after the analysis)

The folder lives in st.session_state, which the dashboard and the interview
page share. It is deleted when the visitor clicks "Delete my data", and any
folder not used for SESSION_TTL_SECONDS is deleted the next time a session
starts (a visitor who just closes the tab). The uploaded resume never goes
here: dashboard.run_agents writes it to a temp file that is deleted as soon
as Agent 1 has read it.

Without INTERVAI_WEB=1 (local and terminal use) nothing changes: the pages
keep using output/ and recordings/.
"""
import logging
import os
import re
import shutil
import tempfile
import time

WEB_ENV = "INTERVAI_WEB"
SESSIONS_ENV = "INTERVAI_SESSIONS_DIR"
SESSION_KEY = "_intervai_session_dirs"
SESSION_PREFIX = "session_"
SESSION_TTL_SECONDS = 2 * 60 * 60          # unused for 2 hours: the visitor has left


def is_web():
    """True when INTERVAI runs as a public web app (INTERVAI_WEB=1 streamlit run dashboard.py)."""
    return os.environ.get(WEB_ENV) == "1"


def sessions_base():
    return os.environ.get(SESSIONS_ENV) or os.path.join(tempfile.gettempdir(), "intervai_sessions")


def sweep_old_sessions(base=None, ttl=SESSION_TTL_SECONDS, now=None, keep=None):
    """Deletes session folders not used for `ttl` seconds (except `keep`).
    Returns the folders deleted. Never raises."""
    base = base or sessions_base()
    now = time.time() if now is None else now
    removed = []
    try:
        names = os.listdir(base)
    except OSError:
        return removed
    for name in names:
        folder = os.path.join(base, name)
        if not name.startswith(SESSION_PREFIX) or not os.path.isdir(folder):
            continue
        if keep and os.path.abspath(folder) == os.path.abspath(keep):
            continue
        try:
            if now - os.path.getmtime(folder) >= ttl:
                shutil.rmtree(folder)
                removed.append(folder)
        except OSError:
            continue
    return removed


def session_dirs(state):
    """This visitor's {"root", "output", "recordings"} folders, created on first
    use (and old abandoned sessions swept then). `state` is st.session_state."""
    dirs = state.get(SESSION_KEY)
    if dirs and os.path.isdir(dirs["root"]):
        try:
            os.utime(dirs["root"])                 # in use: not swept as abandoned
        except OSError:
            pass
        return dirs
    base = sessions_base()
    os.makedirs(base, exist_ok=True)
    sweep_old_sessions(base)
    root = tempfile.mkdtemp(prefix=SESSION_PREFIX, dir=base)
    dirs = {"root": root, "output": os.path.join(root, "output"),
            "recordings": os.path.join(root, "recordings")}
    os.makedirs(dirs["output"])
    os.makedirs(dirs["recordings"])
    state[SESSION_KEY] = dirs
    return dirs


def delete_session(state):
    """Deletes this visitor's folder and everything in it (brief, results,
    scorecard, any recordings). The next page run starts a fresh one."""
    dirs = state.pop(SESSION_KEY, None)
    if dirs:
        shutil.rmtree(dirs["root"], ignore_errors=True)
    return dirs


PRIVACY_NOTE = ("Privacy: your resume is deleted as soon as it has been read, your answers' audio and "
                "video are deleted right after they are analysed, and everything else (job list, "
                "interview brief, results, scorecard) is kept only for your visit, in a folder no other "
                "visitor can see. **Delete my data** removes it at once; otherwise it is deleted "
                "automatically 2 hours after your last click.")


# ---------- what visitors see: no server paths ----------
# On the web a message can contain a server path (an exception, ffmpeg's error, a
# file name), which visitors must not see. shown() replaces every absolute path with
# "[server file]" in web mode and logs the full text in the terminal; locally it
# returns the text unchanged.
log = logging.getLogger("intervai.web")
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [web] %(levelname)s %(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
    log.propagate = False

HIDDEN_PATH = "[server file]"
# An absolute POSIX path (/tmp/x/y.json) or Windows path (C:\\x\\y), but not a URL ("https://...")
ABSOLUTE_PATH = re.compile(r"(?<![\w:/.])(?:/|[A-Za-z]:\\)(?:[^\s'\"<>|*?(),;]+[/\\])*[^\s'\"<>|*?(),;]*")


def hide_paths(text):
    """`text` with every absolute file path replaced by HIDDEN_PATH."""
    return ABSOLUTE_PATH.sub(lambda m: HIDDEN_PATH if len(m.group(0)) > 1 else m.group(0), str(text))


def shown(text, what="message"):
    """A message for the page. Web: paths hidden on the page, the full text in the
    terminal log (when something was hidden). Local: unchanged."""
    text = "" if text is None else str(text)
    if not is_web():
        return text
    safe = hide_paths(text)
    if safe != text:
        log.info("%s shown without server paths; full text: %s", what, text)
    return safe


def server_log(message, *args):
    """Something only the person running the server needs (where files are)."""
    log.info(message, *args)
