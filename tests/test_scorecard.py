"""Tests for the interview scorecard (agents/scorecard.py).

Only FAKE results and brief files in a temp folder: no camera, microphone,
Whisper, MediaPipe or downloads. conftest.py blocks the real embedding model,
so content is "not measured" unless a test installs the fake model below.
"""
import json

import numpy as np
import pytest

import embeddings
import scorecard as sc

BRIEF_CREATED = "2026-11-28T10:00:00"

# The fake embedding model "understands" only these words: one slot per word
VOCAB = ["java", "python", "project", "team", "software", "engineer", "health",
         "hiking", "weekend", "soccer"]


class FakeModel:
    def encode(self, texts, normalize_embeddings=True):
        vectors = np.array([[t.lower().count(w) for w in VOCAB] for t in texts], dtype=float)
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(lengths == 0, 1, lengths)


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(embeddings, "_load_model", lambda: FakeModel())


def words(n, text="word"):
    return " ".join([text] * n)


def speech(transcript, wpm=140.0, fillers=0, pauses=0, speaking=None, filler_words=None):
    """Agent 4-shaped speech metrics. Like Agent 4, words per minute = words
    / speaking time, so the speaking time follows from wpm unless given."""
    count = len(transcript.split())
    if speaking is None:
        speaking = count / wpm * 60.0 if wpm else 1.0
    return {"transcript": transcript, "duration_seconds": speaking + 2, "word_count": count,
            "speaking_seconds": speaking, "words_per_minute": wpm if count >= 5 else None,
            "filler_count": fillers, "filler_rate_per_100_words": 0.0,
            "fillers": filler_words or ({"um": fillers} if fillers else {}),
            "long_pause_count": pauses, "long_pauses": [], "seconds_before_first_word": 0.5}


def vision(eye=70.0, posture=85.0, smile=20.0):
    return {"duration_seconds": 60.0, "frames_analyzed": 300, "face_detected_percent": 98.0,
            "eye_contact_percent": eye, "longest_look_away_seconds": 2.0, "pose_detected_percent": 95.0,
            "posture_upright_percent": posture, "average_shoulder_tilt_degrees": 2.0, "smile_percent": smile}


def question(n, kind="claim", topic="Java", sp=None, vi=None):
    return {"id": n, "kind": kind, "topic": topic, "source": "template",
            "question": f"Question {n} about {topic or 'you'}?", "answered": sp is not None or vi is not None,
            "answer_seconds": 62.0 if (sp or vi) else None, "speech": sp, "vision": vi,
            "errors": [], "recordings": {"audio": None, "video": None}}


def results_doc(questions, brief_created=BRIEF_CREATED, eye=None, posture=None):
    visions = [q["vision"] for q in questions if q["vision"]]
    return {"results_version": 1, "created": "2026-11-28T10:20:00", "mode": "live",
            "brief": {"path": "interview_brief.json", "created": brief_created},
            "job": {"id": "x", "title": "Software Engineer", "company": "Fakeco Health"},
            "questions": questions,
            "overall": {"questions_total": len(questions),
                        "questions_answered": sum(q["answered"] for q in questions),
                        "speech": None,
                        "vision": ({"eye_contact_percent": eye if eye is not None else visions[0]["eye_contact_percent"],
                                    "posture_upright_percent": posture if posture is not None
                                    else visions[0]["posture_upright_percent"],
                                    "smile_percent": 20.0} if visions else None)},
            "settings": {}}


BRIEF = {"brief_version": 1, "created": BRIEF_CREATED, "jobs_source": "demo replay",
         "job": {"id": "x", "title": "Software Engineer", "company": "Fakeco Health", "location": "Remote",
                 "score": 52.6, "key_points": ["software engineer team", "health software"],
                 "gaps": ["Python", "SQL"], "interview_focus": []},
         "candidate": {"skills": ["Java"]}}

# About 40 words each (about 17 s at 140 wpm): real answers are 30-90 s, and
# pace/fillers/pauses need at least MIN_SPEAKING_SECONDS of speech in total
ON_TOPIC = ("In my project I wrote the whole backend in Java with my team and Java made it easy to test. "
            "I designed the classes, reviewed every pull request from the team and we shipped the "
            "project on time with Java and good tests")
OFF_TOPIC = ("On the weekend I like hiking and soccer with my friends and hiking is my favourite thing. "
             "We usually drive to the hills early, walk for a few hours, then play soccer in the park "
             "until it gets dark on the weekend")


def write(tmp_path, results, brief=BRIEF):
    rp, bp = tmp_path / "interview_results.json", tmp_path / "interview_brief.json"
    rp.write_text(json.dumps(results), encoding="utf-8")
    bp.write_text(json.dumps(brief), encoding="utf-8")
    return str(rp), str(bp)


def full_results():
    return results_doc([question(1, "intro", None, speech(ON_TOPIC + " software engineer"), vision()),
                        question(2, "claim", "Java", speech(ON_TOPIC), vision()),
                        question(3, "gap", "Python", speech(OFF_TOPIC), vision())])


# ---------- thresholds ----------

@pytest.mark.parametrize("wpm, score, verdict", [
    (140, 100, "good"), (120, 80, "good"), (160, 80, "good"),       # the 120-160 target is "good"
    (105, 60, "okay"), (175, 60, "okay"),
    (90, 40, "needs work"), (60, 0, "needs work"), (40, 0, "needs work"), (250, 0, "needs work"),
])
def test_pace_thresholds(wpm, score, verdict):
    m = sc.metric("Pace", wpm, "wpm", sc.PACE_POINTS, sc.PACE_TARGET)
    assert (m["score"], m["verdict"]) == (score, verdict)


@pytest.mark.parametrize("points, value, verdict", [
    (sc.FILLER_POINTS, 2, "good"), (sc.FILLER_POINTS, 3, "okay"), (sc.FILLER_POINTS, 5, "needs work"),
    (sc.PAUSE_POINTS, 1, "good"), (sc.PAUSE_POINTS, 1.5, "okay"), (sc.PAUSE_POINTS, 3, "needs work"),
    (sc.EYE_POINTS, 60, "good"), (sc.EYE_POINTS, 45, "okay"), (sc.EYE_POINTS, 20, "needs work"),
    (sc.POSTURE_POINTS, 75, "good"), (sc.POSTURE_POINTS, 60, "okay"), (sc.POSTURE_POINTS, 30, "needs work"),
    (sc.CONTENT_POINTS, 0.40, "good"), (sc.CONTENT_POINTS, 0.30, "okay"), (sc.CONTENT_POINTS, 0.05, "needs work"),
])
def test_verdict_bands_match_the_targets(points, value, verdict):
    assert sc.verdict(round(sc.interpolate(value, points))) == verdict


def test_none_is_not_measured_never_zero():
    m = sc.metric("Pace", None, "wpm", sc.PACE_POINTS, sc.PACE_TARGET)
    assert m["score"] is None and m["verdict"] == "not measured" and m["value"] is None


# ---------- a full interview ----------

def test_full_scorecard_is_built_and_saved(tmp_path, fake_model):
    rp, bp = write(tmp_path, full_results())
    card = sc.make_scorecard(rp, bp)
    saved = json.loads((tmp_path / "scorecard.json").read_text(encoding="utf-8"))
    assert saved["overall"] == card["overall"]
    assert card["job"] == {"title": "Software Engineer", "company": "Fakeco Health", "location": "Remote",
                           "match_score": 52.6, "gaps": ["Python", "SQL"], "jobs_source": "demo replay"}
    m = card["metrics"]
    assert m["pace"]["verdict"] == "good" and m["pace"]["value"] == 140.0
    assert m["fillers"]["value"] == 0.0 and m["pauses"]["value"] == 0.0
    assert m["eye_contact"]["verdict"] == "good" and m["posture"]["verdict"] == "good"
    assert "smile" not in m                                     # shown by Agent 4, not scored
    o = card["overall"]
    assert o["answers_scored"] == 3 and o["answers_too_short"] == 0
    assert o["score"] == round((o["delivery_score"] + o["content_score"]) / 2)
    assert 1 <= len(card["strengths"]) <= 3 and 1 <= len(card["tips"]) <= 3


def test_content_on_topic_beats_off_topic(tmp_path, fake_model):
    rp, bp = write(tmp_path, full_results())
    answers = {a["id"]: a for a in sc.build_scorecard(rp, bp)["answers"]}
    assert answers[2]["verdict"] == "good" and answers[2]["topic_similarity"] > 0.4
    assert answers[3]["verdict"] == "needs work"                # about hiking, asked about Python
    assert answers[3]["score"] < answers[2]["score"]


def test_intro_is_compared_with_job_title_and_key_points(tmp_path, fake_model):
    rp, bp = write(tmp_path, full_results())
    intro = sc.build_scorecard(rp, bp)["answers"][0]
    assert intro["status"] == "scored"
    assert intro["best_key_point"] in BRIEF["job"]["key_points"]
    assert intro["key_point_similarity"] is not None


def test_weak_answer_gets_a_concrete_tip(tmp_path, fake_model):
    rp, bp = write(tmp_path, full_results())
    tips = " ".join(sc.build_scorecard(rp, bp)["tips"])
    assert "Question 3 (Python)" in tips


@pytest.mark.parametrize("wpm, says", [(95.0, "Speak a little faster"), (190.0, "Slow down")])
def test_pace_tip_says_which_way(tmp_path, wpm, says):
    results = results_doc([question(1, "claim", "Java", speech(ON_TOPIC, wpm=wpm), vision())])
    card = sc.build_scorecard(*write(tmp_path, results))
    assert any(t.startswith(says) for t in card["tips"])


def test_fillers_and_pauses_per_minute_with_the_worst_words(tmp_path):
    results = results_doc([question(1, "claim", "Java",
                                    speech(ON_TOPIC, fillers=6, pauses=3, speaking=60.0,
                                           filler_words={"um": 4, "like": 2}), vision())])
    m = sc.build_scorecard(*write(tmp_path, results))["metrics"]
    assert m["fillers"]["value"] == 6.0 and m["fillers"]["verdict"] == "needs work"
    assert "'um' x4" in m["fillers"]["detail"]
    assert m["pauses"]["value"] == 3.0 and m["pauses"]["verdict"] == "needs work"


# ---------- nulls: "not measured", never a crash or a 0 ----------

def test_all_null_results(tmp_path, fake_model):
    results = results_doc([question(1, "intro", None), question(2, "claim", "Java"),
                           question(3, "gap", "Python")])
    card = sc.build_scorecard(*write(tmp_path, results))
    assert all(m["verdict"] == "not measured" and m["score"] is None for m in card["metrics"].values())
    assert all(a["status"] == "not measured" and a["score"] is None for a in card["answers"])
    assert card["overall"]["score"] is None and card["overall"]["verdict"] == "not measured"
    assert card["strengths"] == []
    tips = " ".join(card["tips"])
    assert "were not measured" in tips and "webcam" in tips and "microphone" in tips


def test_half_null_results_score_only_what_was_measured(tmp_path, fake_model):
    # speech for every answer, no video at all (webcam off)
    results = results_doc([question(1, "claim", "Java", speech(ON_TOPIC)),
                           question(2, "gap", "Python", speech(ON_TOPIC))])
    card = sc.build_scorecard(*write(tmp_path, results))
    m = card["metrics"]
    assert m["eye_contact"]["verdict"] == "not measured" and m["posture"]["verdict"] == "not measured"
    assert m["pace"]["score"] is not None
    o = card["overall"]
    assert o["delivery_score"] == round((m["pace"]["score"] + m["fillers"]["score"] + m["pauses"]["score"]) / 3)
    assert o["score"] is not None


def test_null_fields_inside_a_measured_answer(tmp_path):
    sp = speech(ON_TOPIC)
    sp["words_per_minute"] = None                               # Agent 4 couldn't compute a pace
    results = results_doc([question(1, "claim", "Java", sp, vision(eye=None, posture=None))],
                          eye=None, posture=None)
    results["overall"]["vision"] = {"eye_contact_percent": None, "posture_upright_percent": None}
    m = sc.build_scorecard(*write(tmp_path, results))["metrics"]
    assert m["pace"]["verdict"] == "not measured"
    assert m["fillers"]["verdict"] == "good"                    # still measured from the words
    assert m["eye_contact"]["verdict"] == "not measured"


def test_content_not_measured_without_the_embedding_model(tmp_path):
    # no fake model: conftest blocks the real one, like a laptop that never downloaded it
    card = sc.build_scorecard(*write(tmp_path, full_results()))
    assert all(a["status"] == "not measured" and "embedding model" in a["reason"] for a in card["answers"])
    assert card["overall"]["content_score"] is None
    assert card["overall"]["score"] == card["overall"]["delivery_score"]
    assert card["notes"]["embedding_error"]


# ---------- very short answers ----------

def test_very_short_answers_are_too_short_to_judge(tmp_path, fake_model):
    results = results_doc([question(1, "claim", "Java", speech("Java yes", wpm=None, speaking=1.0), vision()),
                           question(2, "gap", "Python", speech(ON_TOPIC), vision())])
    card = sc.build_scorecard(*write(tmp_path, results))
    short = card["answers"][0]
    assert short["status"] == "too short to judge" and short["score"] is None
    assert short["verdict"] == "too short to judge" and short["word_count"] == 2
    assert card["overall"]["answers_too_short"] == 1
    assert any("Question 1 (Java) was too short to judge" in t for t in card["tips"])


def test_too_short_answers_do_not_count_toward_pace(tmp_path):
    fast_short = speech(words(9, "java"), wpm=400.0, speaking=1.35)     # 9 words: under the limit
    results = results_doc([question(1, "claim", "Java", fast_short, vision()),
                           question(2, "gap", "Python", speech(ON_TOPIC, wpm=140.0), vision())])
    assert sc.build_scorecard(*write(tmp_path, results))["metrics"]["pace"]["value"] == 140.0


def test_only_short_answers_means_pace_not_measured(tmp_path):
    results = results_doc([question(1, "claim", "Java", speech("I used Java", speaking=1.0), vision())])
    card = sc.build_scorecard(*write(tmp_path, results))
    assert card["metrics"]["pace"]["verdict"] == "not measured"
    assert card["metrics"]["eye_contact"]["verdict"] == "good"          # video is still judged


# ---------- inputs ----------

def test_results_from_another_brief_are_refused(tmp_path):
    rp, bp = write(tmp_path, results_doc([question(1)], brief_created="2026-11-01T09:00:00"))
    with pytest.raises(sc.ScorecardError, match="different interview brief"):
        sc.build_scorecard(rp, bp)


@pytest.mark.parametrize("missing", ["interview_results.json", "interview_brief.json"])
def test_missing_file_is_a_clear_error(tmp_path, missing):
    rp, bp = write(tmp_path, full_results())
    (tmp_path / missing).unlink()
    with pytest.raises(sc.ScorecardError, match="No interview"):
        sc.build_scorecard(rp, bp)


def test_unreadable_file_is_a_clear_error(tmp_path):
    rp, bp = write(tmp_path, full_results())
    (tmp_path / "interview_results.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(sc.ScorecardError, match="Could not read"):
        sc.build_scorecard(rp, bp)


def test_at_most_three_strengths_and_tips(tmp_path, fake_model):
    bad = speech(OFF_TOPIC, wpm=60.0, fillers=12, pauses=6, speaking=60.0)
    results = results_doc([question(n, "gap", "Python", bad, vision(eye=10, posture=10)) for n in (1, 2, 3)],
                          eye=10, posture=10)
    card = sc.build_scorecard(*write(tmp_path, results))
    assert len(card["tips"]) == 3 and card["strengths"] == []
    assert card["overall"]["verdict"] == "needs work"


def test_printed_summary_handles_nulls(tmp_path):
    lines = []
    results = results_doc([question(1, "intro", None)])
    sc.print_scorecard(sc.build_scorecard(*write(tmp_path, results)), say=lines.append)
    text = "\n".join(lines)
    assert "not measured" in text and "Tips:" in text
