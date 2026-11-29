"""INTERVAI mock interview page: Agent 4's front end, in the browser.

    streamlit run interview_ui.py

Reads output/interview_brief.json (written when a job is chosen in the
dashboard or the orchestrator) and builds the questions with Agent 4's own
functions (agents/interview_agent.py, interview_questions.py). This page is
only a front end: no question, recording or analysis logic is duplicated.

Streamlit reruns this whole script on every click, so everything about the
interview lives in st.session_state.
"""
import json
import os
import re
import sys

import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "agents"))
from interview_agent import (MAX_ANSWER_SECONDS, OUTPUT_DIR, analyse_and_save,  # noqa: E402
                             build_interview, clean_abandoned_recordings, new_answer)
from interview_questions import BriefError  # noqa: E402
from interview_recorder import AnswerRecorder, new_recordings_dir  # noqa: E402
from interview_results import RESULTS_FILENAME, remove_old_results  # noqa: E402
from scorecard import make_scorecard, remove_old_scorecard  # noqa: E402
import browser_recorder  # noqa: E402
import web_session  # noqa: E402

BRIEF_NAME = "interview_brief.json"
DASHBOARD_PAGE = "dashboard.py"         # the app's main page on the web (streamlit run dashboard.py)


# ---------- non-UI logic (plain functions, tested without Streamlit) ----------

def output_dir():
    """Where the brief is: output/ (like the rest of INTERVAI), or the folder
    in INTERVAI_OUTPUT_DIR (the tests use a temp folder). On the web
    (INTERVAI_WEB=1) the visitor's own temporary folder (agents/web_session.py)."""
    if web_session.is_web():
        return web_session.session_dirs(st.session_state)["output"]
    return os.environ.get("INTERVAI_OUTPUT_DIR") or OUTPUT_DIR


def brief_path():
    return os.path.join(output_dir(), BRIEF_NAME)


def recordings_dir():
    """This interview's folder: recordings/<date-time>/ like Agent 4's, under the
    folder in INTERVAI_RECORDINGS_DIR if set (the tests use a temp folder)."""
    if web_session.is_web():
        return new_recordings_dir(web_session.session_dirs(st.session_state)["recordings"])
    base = os.environ.get("INTERVAI_RECORDINGS_DIR")
    return new_recordings_dir(base) if base else new_recordings_dir()


def load_interview(path=None):
    """Agent 4's questions for the current brief: {"brief", "job", "questions"}.
    Raises BriefError (missing, stale or wrong version) with a message for the user."""
    return build_interview(path or brief_path())


# The job title and company come from a job posting on the internet, so they
# are untrusted: no HTML is ever rendered (never unsafe_allow_html), and
# markdown characters are escaped (same rule as dashboard.py).
MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$:=&\"'^])")


def md(text, limit=200):
    """Untrusted text -> safe for st.markdown: one line, at most `limit`
    characters, every markdown character escaped."""
    text = " ".join(str(text if text is not None else "").split())
    if len(text) > limit:
        text = text[:limit - 1].rstrip() + "…"
    return MARKDOWN_SPECIAL.sub(r"\\\1", text)


def job_line(job):
    """'Junior Java Developer at Maplewood Software' (escaped)."""
    title = md(job.get("title") or "this role")
    return f"{title} at {md(job['company'])}" if job.get("company") else title


# One question goes through three phases: "ready" -> (Start answering)
# "recording" -> (Stop) "stopped" -> (Next question / Finish) the next one.
READY, RECORDING, STOPPED = "ready", "recording", "stopped"


def button_states(phase):
    """Which buttons can be clicked in a phase: {"start", "stop", "next"} -> enabled."""
    return {"start": phase == READY, "stop": phase == RECORDING, "next": phase == STOPPED}


SESSION_KEYS = ("interview", "started", "index", "phase", "recorder", "answers", "created", "finished",
                "keep_recordings", "analysis_started", "analysis_error", "results", "recordings_note",
                "recordings_dir", "keep_choice", "scorecard", "scorecard_error")


def clear_session(session):
    """Back to the start page: forgets this interview (results stay in the file)."""
    for key in SESSION_KEYS:
        session.pop(key, None)


def new_session(interview, folder=None, keep_recordings=False):
    """The st.session_state values for a freshly started interview."""
    return {"interview": interview, "started": True, "index": 0, "phase": READY,
            "recorder": None, "answers": [], "created": [], "finished": False,
            "keep_recordings": bool(keep_recordings), "analysis_started": False,
            "analysis_error": None, "results": None, "recordings_note": None,
            "recordings_dir": folder or recordings_dir(), "scorecard": None, "scorecard_error": None}


def device_problems(errors):
    """Agent 4's error strings ("speech: ...", "vision: ...") in words for the user.
    The same prefix is used for recording and analysis problems."""
    names = {"speech": "Speech (microphone)", "vision": "Video (webcam)"}
    out = []
    for error in errors:
        kind, _, text = str(error).partition(": ")
        out.append(f"{names.get(kind, kind)}: {text}" if text else str(error))
    return out


def build_answers(questions, recorded):
    """Agent 4's answer entries (new_answer) for the recorded questions, in order."""
    by_id = {r["id"]: r for r in recorded}
    return [new_answer(q, {k: by_id[q["id"]][k] for k in ("audio", "video", "errors")})
            for q in questions if q["id"] in by_id]


def load_results(path=None):
    """output/interview_results.json as a dict, or None if it is missing or unreadable."""
    try:
        with open(path or os.path.join(output_dir(), RESULTS_FILENAME), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def show_number(value, unit="", decimals=0):
    """A metric value for display: "n/a" when Agent 4 couldn't measure it (None)."""
    if value is None:
        return "n/a"
    return f"{value:.{decimals}f}{unit}"


def overall_metrics(results):
    """The scorecard's top row: (label, value) pairs, "n/a" where not measured."""
    overall = results.get("overall") or {}
    speech, vision = overall.get("speech") or {}, overall.get("vision") or {}
    return [("Words per minute", show_number(speech.get("words_per_minute"))),
            ("Filler words", show_number(speech.get("filler_count"))),
            ("Long pauses", show_number(speech.get("long_pause_count"))),
            ("Eye contact", show_number(vision.get("eye_contact_percent"), "%")),
            ("Upright posture", show_number(vision.get("posture_upright_percent"), "%")),
            ("Smiling", show_number(vision.get("smile_percent"), "%"))]


def question_metrics(question):
    """One answer's numbers as (label, value) pairs, "n/a" where not measured."""
    speech, vision = question.get("speech") or {}, question.get("vision") or {}
    return [("Answer length", show_number(question.get("answer_seconds"), " s")),
            ("Words", show_number(speech.get("word_count"))),
            ("Words per minute", show_number(speech.get("words_per_minute"))),
            ("Filler words", show_number(speech.get("filler_count"))),
            ("Long pauses", show_number(speech.get("long_pause_count"))),
            ("Eye contact", show_number(vision.get("eye_contact_percent"), "%")),
            ("Upright posture", show_number(vision.get("posture_upright_percent"), "%")),
            ("Smiling", show_number(vision.get("smile_percent"), "%"))]


def recordings_note(lines):
    """The recordings line Agent 4 printed at the end ("Recordings deleted." ...), or None."""
    for line in reversed(lines):
        if line.startswith(("Recordings", "No recordings")):
            return line
    return None


# ---------- the page ----------

def go_to_dashboard_button(label):
    """Web: back to the dashboard (the app's main page), where a job is chosen."""
    if st.button(label, type="primary"):
        try:
            st.switch_page(DASHBOARD_PAGE)
        except Exception:                      # this page was started on its own, not inside the dashboard app
            st.info("Open the dashboard to choose a job.")


def no_brief(error):
    if web_session.is_web():                   # visitors: no file names, no command lines
        web_session.server_log("no usable interview brief: %s", error)
        st.info("There is no interview to start yet. Choose a job on the dashboard first.")
        go_to_dashboard_button("Go to the dashboard")
        return
    st.error("There is no interview to start yet.\n\n"
             f"{error}\n\n"
             "Choose a job first: in the dashboard (`streamlit run dashboard.py`) click "
             "**Confirm and prepare the interview**, or run the orchestrator and pick a job. "
             "Then reload this page.")


def start_page(interview):
    job, questions = interview["job"], interview["questions"]
    st.subheader(f"Mock interview: {job_line(job)}")
    st.markdown(f"**{len(questions)} questions.** For each one you will start and stop the "
                "recording yourself, and answer out loud while looking at the camera.")
    if web_session.is_web():
        st.info("Your answers are recorded by your browser (your camera and microphone) and sent to "
                "this server only to be analysed. The audio and video are deleted right after the "
                "analysis; nothing is shared with other visitors or kept.")
    else:
        st.info("Your answers (microphone and webcam) are recorded and analysed on this computer "
                "only. Nothing is uploaded.")
    if web_session.is_web():                 # a public server never keeps visitors' recordings
        keep = False
        st.caption(web_session.PRIVACY_NOTE)
    else:
        keep = st.checkbox("Keep my recordings on this computer", value=False, key="keep_choice",
                           help="Off: the audio and video are deleted as soon as they are analysed.")
    if st.button("Start the interview", type="primary"):
        remove_old_results(output_dir())     # a half-finished run must never show old results
        remove_old_scorecard(output_dir())
        folder = recordings_dir()
        clean_abandoned_recordings(os.path.dirname(folder), current=folder)   # a crashed or closed run's files
        st.session_state.update(new_session(interview, folder, keep_recordings=keep))
        st.rerun()


def store_answer(question, got):
    """Keeps one recorded answer ({"audio", "video", "errors", "created"}) and moves on to "stopped"."""
    s = st.session_state
    s["answers"].append({"id": question["id"], **{k: got[k] for k in ("audio", "video", "errors")}})
    s["created"] += got.get("created", [])       # the only files the policy may delete
    s["recorder"], s["phase"] = None, STOPPED


def browser_recording(question):
    """Web: the visitor's own camera and microphone (agents/browser_recorder.py),
    with an audio-only answer (st.audio_input) if the camera can't be used."""
    s = st.session_state
    got = browser_recorder.record_in_browser(f"answer_{question['id']}", MAX_ANSWER_SECONDS)
    if got["answer"]:
        with st.spinner("Saving your answer..."):
            store_answer(question, browser_recorder.save_browser_answer(
                got["answer"], s["recordings_dir"], question["id"]))
        st.rerun()
    if got["error"]:
        st.warning(f"{md(web_session.shown(got['error'], 'browser error'), limit=200)} "
                   "You can answer with audio only below "
                   "(eye contact and posture are then not measured).")
    with st.expander("Camera not working? Answer with audio only", expanded=bool(got["error"])):
        audio = st.audio_input("Record your answer", key=f"audio_{question['id']}")
        if audio is not None and st.button("Use this audio answer", key=f"use_audio_{question['id']}"):
            with st.spinner("Saving your answer..."):
                store_answer(question, browser_recorder.save_audio_only(
                    audio.getvalue(), s["recordings_dir"], question["id"],
                    reason="answered with audio only (no camera)"))
            st.rerun()


def question_page():
    """One question at a time: Start answering -> Stop -> Next question / Finish."""
    s = st.session_state
    questions = s["interview"]["questions"]
    index, phase = s["index"], s["phase"]
    question = questions[index]
    last = index == len(questions) - 1

    st.caption(f"Question {index + 1} of {len(questions)}")
    st.subheader(md(question["question"], limit=1000))   # Agent 4's template + topics from the posting

    if web_session.is_web():                  # on a server: record in the visitor's browser
        if phase != STOPPED:
            browser_recording(question)
        else:
            stopped_message(s["answers"][index])
        if st.button("Finish" if last else "Next question", disabled=phase != STOPPED):
            if last:
                s["finished"] = True
            else:
                s["index"], s["phase"] = index + 1, READY
            st.rerun()
        return

    recorder = s.get("recorder")
    if phase == RECORDING:
        if recorder is not None and recorder.recording:
            st.warning(f"Recording (up to {MAX_ANSWER_SECONDS} s). Look at the camera and answer out "
                       "loud, then click **Stop**.")
        else:
            st.warning("The recording has ended (time limit reached or no device could record). "
                       "Click **Stop** to continue.")
    elif phase == STOPPED:
        stopped_message(s["answers"][index])

    enabled = button_states(phase)
    start_col, stop_col, next_col = st.columns(3)
    if start_col.button("Start answering", type="primary", disabled=not enabled["start"]):
        recorder = AnswerRecorder(question["id"], s["recordings_dir"])
        recorder.start()
        s["recorder"], s["phase"] = recorder, RECORDING
        st.rerun()
    if stop_col.button("Stop", disabled=not enabled["stop"]):
        got = s["recorder"].stop()
        s["answers"].append({"id": question["id"], **got})
        s["created"] += s["recorder"].created_files()     # the only files the policy may delete
        s["recorder"], s["phase"] = None, STOPPED
        st.rerun()
    if next_col.button("Finish" if last else "Next question", disabled=not enabled["next"]):
        if last:
            s["finished"] = True
        else:
            s["index"], s["phase"] = index + 1, READY
        st.rerun()


def stopped_message(got):
    """After a question was recorded: success or nothing, and any device problems."""
    if got["audio"] or got["video"]:
        st.success("Answer recorded.")
    else:
        st.error("Nothing could be recorded for this question.")
    for problem in device_problems(got["errors"]):
        st.caption(web_session.shown(problem, "recording problem"))


def analyse():
    """Runs Agent 4's analysis once (Whisper + MediaPipe, about 10 seconds), with a
    progress line per answer. Saves output/interview_results.json and applies the
    recordings policy (deleted unless "Keep my recordings" was ticked)."""
    s = st.session_state
    s["analysis_started"] = True
    answers = build_answers(s["interview"]["questions"], s["answers"])
    said = []
    with st.status("Analysing your answers...", expanded=True) as status:
        def progress(number, total):
            status.update(label=f"Analysing answer {number} of {total}...")
            st.write(f"Analysing answer {number} of {total}...")
        try:
            results = analyse_and_save(answers, s["interview"]["brief"], brief_path(), "live",
                                       s["recordings_dir"], keep_recordings=s["keep_recordings"],
                                       created=s["created"], say=said.append, on_answer=progress)
        except Exception as e:                 # keep the page alive and say what happened
            status.update(label="The analysis failed", state="error", expanded=False)
            s["analysis_error"] = f"{type(e).__name__}: {e}"
            return
        status.update(label="Scoring your answers...")
        try:                                   # agents/scorecard.py: scores, tips, output/scorecard.json
            s["scorecard"] = make_scorecard(os.path.join(output_dir(), RESULTS_FILENAME), brief_path())
        except Exception as e:                 # the raw numbers are still shown
            s["scorecard_error"] = f"{type(e).__name__}: {e}"
        status.update(label="Analysis finished", state="complete", expanded=False)
    s["results"], s["recordings_note"] = results, recordings_note(said)


def results_page():
    s = st.session_state
    if s["analysis_error"]:
        st.error(web_session.shown(f"Your answers could not be analysed. ({s['analysis_error']})",
                                   "analysis error"))
        interview_again_button()
        return
    results = load_results() or s["results"]     # the saved file is the source of the scorecard
    overall = results["overall"]
    answered, total = overall["questions_answered"], overall["questions_total"]
    if answered:
        st.success(f"Analysed {answered} of {total} answers.")
    else:
        st.error("None of your answers could be analysed, so there is no scorecard. Check that "
                 "the microphone and webcam work and are not used by another app, then try again.")
    for q in results["questions"]:
        for problem in device_problems(q["errors"]):
            st.caption(web_session.shown(f"Question {q['id']}: {problem}", "analysis problem"))
    if s["recordings_note"]:
        st.caption(web_session.shown(s["recordings_note"], "recordings note"))
    if answered:
        scorecard_view(s.get("scorecard"), s.get("scorecard_error"))
        with st.expander("Raw numbers"):
            scorecard(results)
    interview_again_button()


def score_text(score):
    """'90/100', or 'not measured' (scorecard.py never turns a missing value into 0)."""
    return "not measured" if score is None else f"{score}/100"


def scorecard_view(card, error=None):
    """agents/scorecard.py's result: the overall score next to the job match, the
    per-metric scores with verdicts, each answer's content score, strengths and tips.
    Topics, tips and job details can contain text from the job posting: escaped."""
    st.subheader("Your scorecard")
    if not card:
        st.warning(f"The scorecard could not be built "
                   f"({md(web_session.shown(error or 'no scorecard', 'scorecard error'), limit=300)}). "
                   "The raw numbers are below.")
        return
    o, job = card["overall"], card["job"]
    left, right = st.columns(2)
    left.metric("Interview score", score_text(o["score"]), o["verdict"], delta_color="off", delta_arrow="off")
    right.metric("Job match (Agents 1-3)", score_text(None if job.get("match_score") is None
                                                       else round(job["match_score"])),
                 "not available" if job.get("match_score") is None else None, delta_color="off", delta_arrow="off")
    st.caption(f"{job_line(job)}. Delivery {score_text(o['delivery_score'])}, "
               f"content {score_text(o['content_score'])}."
               + (f" Gaps for this job: {md(', '.join(job['gaps']), limit=200)}." if job.get("gaps") else ""))
    metrics = list(card["metrics"].values())
    for col, m in zip(st.columns(len(metrics)), metrics):
        col.metric(m["label"], score_text(m["score"]), m["verdict"], delta_color="off", delta_arrow="off",
                   help=f"Target: {m['target']}")
        value = "not measured" if m["value"] is None else f"{m['value']:g} {m['unit']}"
        col.caption(md(value, limit=60))
    st.markdown("**Answers (content)**")
    for a in card["answers"]:
        label = f"Question {a['id']}" + (f" ({md(a['topic'], limit=80)})" if a.get("topic") else "")
        result = score_text(a["score"]) + f", {a['verdict']}" if a["status"] == "scored" else a["verdict"]
        st.markdown(f"- {label}: {md(result, limit=80)}")
    for title, items, empty in (("Strengths", card["strengths"], "No clear strengths yet."),
                                ("Tips", card["tips"], "No tips: well done.")):
        st.markdown(f"**{title}**")
        for item in items or [empty]:
            st.markdown(f"- {md(item, limit=400)}")
    st.caption("All scores use simple heuristic thresholds (README, Scorecard), not a validated "
               "rating. Content is how closely each answer matches its topic (embeddings), "
               "not how good the answer is.")


def scorecard(results):
    """The raw numbers from interview_results.json (shown in the "Raw numbers" expander)."""
    metrics = overall_metrics(results)
    for row in (metrics[:3], metrics[3:]):
        for col, (label, value) in zip(st.columns(3), row):
            col.metric(label, value)
    st.caption("Eye contact, posture and smile are heuristics on face and body landmarks "
               "(MediaPipe), not a trained classifier. They depend on where the camera is and how "
               "far away you sit, so treat them as rough guides.")
    for q in results["questions"]:
        label = f"Question {q['id']}" + ("" if q.get("answered") else " (not analysed)")
        st.markdown(f"**{label}**")             # a heading: Streamlit can't nest expanders
        st.text(q.get("question") or "")                  # plain text, never HTML or markdown
        speech = q.get("speech") or {}
        st.caption("Transcript")
        transcript = speech.get("transcript")
        st.text(transcript if transcript else "No transcript.")
        numbers = question_metrics(q)
        for row in (numbers[:4], numbers[4:]):
            for col, (name, value) in zip(st.columns(4), row):
                col.metric(name, value)
        for problem in device_problems(q.get("errors") or []):
            st.caption(web_session.shown(problem, "analysis problem"))


def interview_again_button():
    if st.button("Interview again"):
        clear_session(st.session_state)
        st.rerun()
    if web_session.is_web() and st.button("Delete my data"):
        clear_session(st.session_state)
        web_session.delete_session(st.session_state)   # brief, results, scorecard: all gone
        st.session_state["data_deleted"] = True
        st.rerun()


def data_deleted_page():
    """Web, right after Delete my data: say so, and offer a new interview."""
    st.success("Your data has been deleted.")
    st.markdown("Nothing from your visit is kept on the server. To practise again, choose a job on "
                "the dashboard.")
    go_to_dashboard_button("Start a new interview")


def main():
    st.set_page_config(page_title="INTERVAI - mock interview", layout="centered")
    st.title("INTERVAI: mock interview")
    if st.session_state.get("finished"):
        if not st.session_state.get("analysis_started"):
            analyse()                          # once: never again on a rerun
        results_page()
        return
    if st.session_state.get("started"):
        question_page()
        return
    try:
        interview = load_interview()
    except BriefError as e:
        if web_session.is_web() and st.session_state.get("data_deleted"):
            data_deleted_page()                # not "no interview yet": they just deleted it
        else:
            no_brief(e)
        return
    st.session_state.pop("data_deleted", None)  # a new brief: a new interview, the note is old
    start_page(interview)


if __name__ == "__main__":
    main()
