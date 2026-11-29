"""Interview scorecard: turns Agent 4's raw measurements into scores, verdicts,
strengths and tips, next to the job match from Agents 1-3.

    from scorecard import make_scorecard
    card = make_scorecard("output/interview_results.json", "output/interview_brief.json")
    # also saved to output/scorecard.json

    python agents/scorecard.py          # builds it from the files in output/ and prints it

Inputs: output/interview_results.json (Agent 4) and output/interview_brief.json
(the orchestrator). The results must belong to that brief (same "created").

What it scores, each 0-100 with a verdict ("good" >= 80, "okay" >= 50, else
"needs work"):
  delivery  pace (words per minute), filler words per minute, long pauses per
            minute, eye contact, upright posture: from Agent 4's numbers
  content   per answer: embedding similarity (Agent 3's MiniLM model, no LLM)
            between the transcript and the question's topic (or, for the intro
            and closing questions, the job title and the job's key points)
  overall   half delivery, half content (or whichever part was measured)

ALL THRESHOLDS ARE HEURISTICS: common public-speaking advice, and for content
the similarities measured on a handful of sample answers (README, "Scorecard").
They are not validated against real interview outcomes. Smiling is shown by
Agent 4 but not scored (it depends too much on the person and the question).

Anything Agent 4 couldn't measure (None) is "not measured": it is skipped,
never scored as 0. An answer with fewer than MIN_WORDS words is "too short to
judge": it gets no content score and its speech doesn't count toward pace,
fillers or pauses (a 3-word answer can't have a meaningful pace).
"""
import json
import os
import sys
from datetime import datetime

from embeddings import EmbeddingError, embed, split_chunks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT, "output")
SCORECARD_FILENAME = "scorecard.json"
SCORECARD_VERSION = 1

GOOD, OKAY, NEEDS_WORK = "good", "okay", "needs work"
NOT_MEASURED, TOO_SHORT = "not measured", "too short to judge"

# ---------- thresholds (heuristics) ----------
# Every score is a straight line between the points below (x -> score), flat
# beyond the first and last point. The points are placed so that the verdict
# bands match the target in words: "good" (score >= 80) exactly where the
# target says, "okay" (50-80) a bit outside it, "needs work" (< 50) beyond.
GOOD_FROM, OKAY_FROM = 80, 50

# Pace: 120-160 words per minute is the usual advice for clear speech in an
# interview or presentation (slower sounds hesitant, faster is hard to follow).
# Peak at 140; 120 and 160 score 80 (still good); about 97 or 183 score 50.
PACE_POINTS = [(60, 0), (90, 40), (120, 80), (140, 100), (160, 80), (190, 40), (220, 0)]
PACE_TARGET = "120-160 words per minute"

# Filler words ("um", "uh", "like" used as a filler...) per minute of speaking.
# A few are normal in speech; more than about 2 a minute starts to be noticed,
# more than 4 distracts. 2/min scores 80, 4/min scores 50, 8/min scores 0.
FILLER_POINTS = [(0, 100), (2, 80), (4, 50), (8, 0)]
FILLER_TARGET = "at most 2 filler words per minute"

# Long pauses (silences over 2 s between words, Agent 4's LONG_PAUSE_SECONDS)
# per minute of speaking. One now and then is thinking time; more than about
# 2 a minute sounds like losing the thread. 1/min scores 80, 2/min 50, 4/min 0.
PAUSE_POINTS = [(0, 100), (1, 80), (2, 50), (4, 0)]
PAUSE_TARGET = "at most 1 long pause per minute"

# Eye contact: share of video frames where Agent 4 judged the face to look at
# the camera. Looking at the camera about 60% of the time or more reads as
# engaged on video; 40% scores 50. (Agent 4's own judgment is a heuristic too.)
EYE_POINTS = [(0, 0), (40, 50), (60, 80), (80, 100)]
EYE_TARGET = "looking at the camera at least 60% of the time"

# Posture: share of frames with shoulders level and the head above them
# (Agent 4's "upright"). 75%+ is good, 50% scores 50.
POSTURE_POINTS = [(0, 0), (50, 50), (75, 80), (90, 100)]
POSTURE_TARGET = "sitting upright at least 75% of the time"

# Content: cosine similarity (MiniLM) between the answer and its topic. On
# sample answers (README) on-topic answers scored 0.43-0.60 against their
# topic, off-topic ones under 0.10, and a vague "I'm a hard worker" intro
# about 0.27 against the job title and key points. So 0.40 -> 80 (good),
# 0.25 -> 50 (okay), 0.10 or less -> 0. It measures "is it about the topic",
# not "is it a good answer": repeating the question also scores high.
CONTENT_POINTS = [(0.10, 0), (0.25, 50), (0.40, 80), (0.55, 100)]
CONTENT_TARGET = "the answer talks about the question's topic"

MIN_WORDS = 10                  # fewer words: "too short to judge"
MIN_SPEAKING_SECONDS = 10       # less speech in total: pace, fillers and pauses are not measured
TOP_N = 3                       # strengths and tips


class ScorecardError(Exception):
    """No scorecard can be built: a file is missing or unreadable, or the
    results belong to a different brief."""


def interpolate(x, points):
    """The score at x on the straight lines between `points` [(x, score), ...]."""
    if x <= points[0][0]:
        return float(points[0][1])
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return float(points[-1][1])


def verdict(score):
    if score is None:
        return NOT_MEASURED
    return GOOD if score >= GOOD_FROM else OKAY if score >= OKAY_FROM else NEEDS_WORK


def _round(value, digits=1):
    return None if value is None else round(float(value), digits)


def metric(label, value, unit, points, target, detail=None):
    """One delivery metric: score + verdict, or "not measured" when value is None."""
    score = None if value is None else round(interpolate(value, points))
    return {"label": label, "value": _round(value), "unit": unit, "score": score,
            "verdict": verdict(score), "target": target, "detail": detail}


# ---------- reading the inputs ----------

def _load(path, what):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise ScorecardError(f"No {what} at {path}.") from None
    except (OSError, ValueError) as e:
        raise ScorecardError(f"Could not read the {what} {path}: {type(e).__name__}") from None
    if not isinstance(data, dict):
        raise ScorecardError(f"{path} is not an {what}.")
    return data


def load_inputs(results_path, brief_path):
    """(results, brief), after checking the results were made from this brief."""
    results = _load(results_path, "interview results file")
    brief = _load(brief_path, "interview brief")
    made_from = (results.get("brief") or {}).get("created")
    if not made_from or made_from != brief.get("created"):
        raise ScorecardError(
            f"The interview results were made from a different interview brief "
            f"(results: {made_from!r}, brief: {brief.get('created')!r}). Run the interview again "
            "for the job you chose.")
    return results, brief


# ---------- delivery ----------

def word_count(answer):
    return int((answer.get("speech") or {}).get("word_count") or 0)


def judged(answer):
    """Answers with enough words to judge (speech measured, >= MIN_WORDS words)."""
    return answer.get("speech") is not None and word_count(answer) >= MIN_WORDS


def delivery_metrics(results):
    """Pace, fillers, pauses (from the answers long enough to judge) and eye
    contact, posture (Agent 4's frame-weighted overall numbers)."""
    speech = [a["speech"] for a in results.get("questions") or [] if judged(a)]
    paced = [s for s in speech if s.get("words_per_minute") is not None]
    paced_seconds = sum(s.get("speaking_seconds") or 0 for s in paced)
    pace = (sum(s["word_count"] for s in paced) / (paced_seconds / 60.0)
            if paced_seconds >= MIN_SPEAKING_SECONDS else None)

    speaking_seconds = sum(s.get("speaking_seconds") or 0 for s in speech)
    minutes = speaking_seconds / 60.0 if speaking_seconds >= MIN_SPEAKING_SECONDS else None
    fillers = sum(s.get("filler_count") or 0 for s in speech)
    pauses = sum(s.get("long_pause_count") or 0 for s in speech)
    by_word = {}
    for s in speech:
        for word, n in (s.get("fillers") or {}).items():
            by_word[word] = by_word.get(word, 0) + n
    top_fillers = ", ".join(f"'{w}' x{n}" for w, n in sorted(by_word.items(), key=lambda kv: -kv[1])[:3])

    vision = (results.get("overall") or {}).get("vision") or {}
    return {
        "pace": metric("Pace", pace, "words per minute", PACE_POINTS, PACE_TARGET),
        "fillers": metric("Filler words", fillers / minutes if minutes else None, "per minute",
                          FILLER_POINTS, FILLER_TARGET,
                          detail=(f"{fillers} in total" + (f": {top_fillers}" if top_fillers else ""))
                          if minutes else None),
        "pauses": metric("Long pauses", pauses / minutes if minutes else None, "per minute",
                         PAUSE_POINTS, PAUSE_TARGET,
                         detail=f"{pauses} silences over 2 s in total" if minutes else None),
        "eye_contact": metric("Eye contact", vision.get("eye_contact_percent"), "% of the time",
                              EYE_POINTS, EYE_TARGET),
        "posture": metric("Upright posture", vision.get("posture_upright_percent"), "% of the time",
                          POSTURE_POINTS, POSTURE_TARGET),
    }


# ---------- content ----------

def reference_texts(answer, job):
    """What an answer should be about: (topic texts, key points). Questions
    about a topic (a gap, a skill, a project) are compared with the topic; the
    intro and closing questions (no topic) with the job title and key points."""
    topic = (answer.get("topic") or "").strip()
    if topic:
        return [topic], []
    title = " at ".join(p for p in (job.get("title"), job.get("company")) if p) or "this job"
    return [title], [k for k in job.get("key_points") or [] if k]


def best_similarity(chunk_vectors, ref_vectors):
    """The best match between any part of the answer and any reference text."""
    return float((chunk_vectors @ ref_vectors.T).max())


def content_scores(results, job):
    """One entry per question: status "scored", "too short to judge" or "not
    measured" (no transcript, or the embedding model is unavailable)."""
    entries, todo = [], []
    for a in results.get("questions") or []:
        entry = {"id": a.get("id"), "kind": a.get("kind"), "topic": a.get("topic"),
                 "question": a.get("question"), "word_count": word_count(a) if a.get("speech") else None,
                 "status": NOT_MEASURED, "score": None, "verdict": NOT_MEASURED,
                 "topic_similarity": None, "key_point_similarity": None, "best_key_point": None,
                 "reason": None}
        transcript = ((a.get("speech") or {}).get("transcript") or "").strip()
        if a.get("speech") is None or not transcript:
            entry["reason"] = "no transcript (the microphone or speech analysis did not work)"
        elif word_count(a) < MIN_WORDS:
            entry.update(status=TOO_SHORT, verdict=TOO_SHORT,
                         reason=f"{word_count(a)} words (at least {MIN_WORDS} are needed)")
        else:
            todo.append((entry, transcript))
        entries.append(entry)
    if not todo:
        return entries, None
    try:
        for entry, transcript in todo:
            refs, key_points = reference_texts(entry, job)
            chunks = embed(split_chunks(transcript))
            topic_sim = best_similarity(chunks, embed(refs))
            similarity = topic_sim
            if key_points:
                kp_vectors = embed(key_points)
                per_kp = (chunks @ kp_vectors.T).max(axis=0)
                best = int(per_kp.argmax())
                entry["key_point_similarity"] = round(float(per_kp[best]), 3)
                entry["best_key_point"] = key_points[best]
                similarity = (topic_sim + float(per_kp[best])) / 2       # job title and key points count equally
            score = round(interpolate(similarity, CONTENT_POINTS))
            entry.update(status="scored", score=score, verdict=verdict(score),
                         topic_similarity=round(topic_sim, 3))
    except EmbeddingError as e:
        for entry, _ in todo:
            entry.update(status=NOT_MEASURED, score=None, verdict=NOT_MEASURED,
                         topic_similarity=None, key_point_similarity=None, best_key_point=None,
                         reason=f"the embedding model is not available ({e})")
        return entries, str(e)
    return entries, None


# ---------- strengths and tips ----------

def _fmt(value, digits=0):
    return f"{value:.{digits}f}"


def metric_strength(key, m):
    v = m["value"]
    return {"pace": f"Clear pace: {_fmt(v)} words per minute (target {PACE_TARGET}).",
            "fillers": f"Few filler words: {_fmt(v, 1)} per minute.",
            "pauses": f"Smooth delivery: {_fmt(v, 1)} long pauses per minute.",
            "eye_contact": f"Good eye contact: looking at the camera {_fmt(v)}% of the time.",
            "posture": f"Confident posture: upright {_fmt(v)}% of the time."}[key]


def metric_tip(key, m):
    v = m["value"]
    if key == "pace":
        if v < 120:
            return (f"Speak a little faster: you averaged {_fmt(v)} words per minute (target 120-160). "
                    "Practise each answer out loud once so you don't have to search for words.")
        return (f"Slow down: you averaged {_fmt(v)} words per minute (target 120-160). "
                "Pause for a breath after each main point.")
    if key == "fillers":
        return (f"Cut filler words: {_fmt(v, 1)} per minute ({m['detail']}). "
                "When you need time to think, stay silent for a second instead.")
    if key == "pauses":
        return (f"Fewer long silences: {_fmt(v, 1)} pauses over 2 s per minute. Plan each answer as "
                "situation, action, result, so you always know what comes next.")
    if key == "eye_contact":
        return (f"Look at the camera more: {_fmt(v)}% of the time (aim for 60%+). Put the camera at eye "
                "level and keep any notes right next to it.")
    return (f"Sit upright: {_fmt(v)}% of the time (aim for 75%+). Keep both shoulders level and "
            "visible in the camera.")


def answer_label(a):
    return f"Question {a['id']}" + (f" ({a['topic']})" if a.get("topic") else "")


def strengths_and_tips(metrics, answers, job):
    """The TOP_N best "good" results as strengths, and TOP_N tips: the weakest
    scores first, then answers too short to judge, then things not measured,
    then the job's gaps."""
    scored = [(m["score"], metric_strength(k, m), metric_tip(k, m), k)
              for k, m in metrics.items() if m["score"] is not None]
    for a in answers:
        if a["status"] != "scored":
            continue
        refs = f"'{a['topic']}'" if a.get("topic") else "this job"
        strength = f"On-topic answer to {answer_label(a)} (content {a['score']}/100)."
        if a.get("topic"):
            tip = (f"Answer {answer_label(a)} more directly: name {refs} early and give one concrete "
                   "example of what you did and what came of it.")
        else:
            point = f" such as '{a['best_key_point']}'" if a.get("best_key_point") else ""
            tip = (f"Tie {answer_label(a)} to the job: mention what this role is about{point} "
                   "and why you fit it.")
        scored.append((a["score"], strength, tip, f"answer {a['id']}"))

    strengths = [s for score, s, _, _ in sorted(scored, key=lambda t: -t[0]) if score >= GOOD_FROM][:TOP_N]
    tips = [t for score, _, t, _ in sorted(scored, key=lambda t: t[0]) if score < GOOD_FROM]

    short = [answer_label(a) for a in answers if a["status"] == TOO_SHORT]
    if short:
        tips.append(f"{', '.join(short)} {'was' if len(short) == 1 else 'were'} too short to judge "
                    f"(under {MIN_WORDS} words). Aim for 30-90 seconds: the situation, what you did, "
                    "and the result.")
    if metrics["eye_contact"]["score"] is None and metrics["posture"]["score"] is None:
        tips.append("Eye contact and posture were not measured: check that the webcam is on and shows "
                    "your face and shoulders.")
    if metrics["pace"]["score"] is None and not short:
        tips.append("Pace, filler words and pauses were not measured: check that the microphone works "
                    "and answer each question out loud.")
    gaps = [g for g in job.get("gaps") or [] if g]
    if gaps:
        tips.append(f"Prepare for this job's gaps ({', '.join(gaps[:3])}): have one sentence ready on "
                    "how you are learning each one.")
    return strengths, tips[:TOP_N]


# ---------- the scorecard ----------

def mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values)) if values else None


def build_scorecard(results_path, brief_path):
    """Reads both files and returns the scorecard dict (see the top of the file)."""
    results, brief = load_inputs(results_path, brief_path)
    job = brief.get("job") or {}
    metrics = delivery_metrics(results)
    answers, embedding_error = content_scores(results, job)

    delivery = mean(m["score"] for m in metrics.values())
    content = mean(a["score"] for a in answers if a["status"] == "scored")
    overall = mean([delivery, content])           # half and half, or the part that was measured
    strengths, tips = strengths_and_tips(metrics, answers, job)
    return {
        "scorecard_version": SCORECARD_VERSION,
        "created": datetime.now().isoformat(timespec="seconds"),
        "results_created": results.get("created"),
        "brief_created": brief.get("created"),
        "job": {"title": job.get("title"), "company": job.get("company"),
                "location": job.get("location"), "match_score": job.get("score"),
                "gaps": list(job.get("gaps") or []), "jobs_source": brief.get("jobs_source")},
        "overall": {"score": overall, "verdict": verdict(overall),
                    "delivery_score": delivery, "delivery_verdict": verdict(delivery),
                    "content_score": content, "content_verdict": verdict(content),
                    "questions_total": len(results.get("questions") or []),
                    "answers_scored": sum(a["status"] == "scored" for a in answers),
                    "answers_too_short": sum(a["status"] == TOO_SHORT for a in answers)},
        "metrics": metrics,
        "answers": answers,
        "strengths": strengths,
        "tips": tips,
        "notes": {"heuristics": "All thresholds are heuristics (README, Scorecard), not validated "
                                "against real interview outcomes.",
                  "content": "Content = embedding similarity to the topic (MiniLM), not answer quality.",
                  "embedding_error": embedding_error},
    }


def save_scorecard(card, out_dir=OUTPUT_DIR):
    """Writes out_dir/scorecard.json (all at once) and returns the path."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, SCORECARD_FILENAME)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2, ensure_ascii=False)
    os.replace(path + ".tmp", path)
    return path


def remove_old_scorecard(out_dir=OUTPUT_DIR):
    """Deletes out_dir/scorecard.json, so it exists only for the latest interview
    (called when a new interview starts, like Agent 4's remove_old_results)."""
    try:
        os.remove(os.path.join(out_dir, SCORECARD_FILENAME))
    except FileNotFoundError:
        pass


def make_scorecard(results_path, brief_path, out_dir=None):
    """build_scorecard + save_scorecard (next to the results by default)."""
    card = build_scorecard(results_path, brief_path)
    save_scorecard(card, out_dir or os.path.dirname(os.path.abspath(results_path)))
    return card


def print_scorecard(card, say=print):
    o, job = card["overall"], card["job"]
    say(f"\nScorecard: {job['title']}" + (f" at {job['company']}" if job.get("company") else "")
        + (f" (job match {job['match_score']})" if job.get("match_score") is not None else ""))
    say(f"Overall: {o['score'] if o['score'] is not None else 'not measured'} ({o['verdict']})"
        f"  delivery {o['delivery_score']}, content {o['content_score']}")
    for m in card["metrics"].values():
        value = "not measured" if m["value"] is None else f"{m['value']} {m['unit']}"
        say(f"  {m['label']:<16} {str(m['score'] if m['score'] is not None else '-'):>4}  "
            f"{m['verdict']:<12} {value}")
    for a in card["answers"]:
        say(f"  {answer_label(a):<30} {str(a['score'] if a['score'] is not None else '-'):>4}  {a['verdict']}")
    for title, items in (("Strengths", card["strengths"]), ("Tips", card["tips"])):
        say(f"{title}:")
        for item in items or ["none yet"]:
            say(f"  - {item}")


if __name__ == "__main__":
    try:
        card = make_scorecard(os.path.join(OUTPUT_DIR, "interview_results.json"),
                              os.path.join(OUTPUT_DIR, "interview_brief.json"))
    except ScorecardError as e:
        print(f"No scorecard: {e}", file=sys.stderr)
        sys.exit(1)
    print_scorecard(card)
    print(f"\nSaved to {os.path.relpath(os.path.join(OUTPUT_DIR, SCORECARD_FILENAME), ROOT)}")
