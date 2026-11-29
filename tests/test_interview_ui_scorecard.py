"""The scorecard on the mock interview page (interview_ui.py + agents/scorecard.py).

Reuses the fake devices, fake analysers and temp folders of
tests/test_interview_ui.py: nothing is recorded, analysed or downloaded.
conftest.py blocks the real embedding model, so content is "not measured"
unless a test says otherwise. All data is fake.
"""
import json

import interview_speech
import scorecard
from test_interview_ui import BRIEF, SPEECH, answer_all, env, new_app, start, write_brief  # noqa: F401


def metric_values(at):
    """The scorecard's metrics (outside the "Raw numbers" expander): label -> (value, verdict)."""
    raw = next(e for e in at.expander if e.label == "Raw numbers")
    raw_ids = {id(m) for m in raw.metric}
    return {m.label: (m.value, m.delta) for m in at.metric if id(m) not in raw_ids}


def markdown(at):
    return [m.value for m in at.markdown]


def test_scorecard_is_shown_with_scores_verdicts_and_tips(env):
    write_brief(env)
    at = answer_all(start(new_app()))
    assert not at.exception
    assert at.subheader[-1].value == "Your scorecard"
    values = metric_values(at)
    # pace: 10 words in 4 s per answer = 150 words per minute -> 80-100, good
    assert values["Pace"][1] == "good" and values["Pace"][0].endswith("/100")
    assert values["Upright posture"] == ("not measured", "not measured")   # posture None in the fakes
    assert values["Interview score"][0].endswith("/100")
    assert values["Job match (Agents 1-3)"] == ("not measured", "not available")   # this brief has no score
    page = markdown(at)
    assert "**Strengths**" in page and "**Tips**" in page
    assert any("Question 1" in m and "not measured" in m for m in page)     # no embedding model here
    saved = json.loads((env["out"] / "scorecard.json").read_text(encoding="utf-8"))
    assert saved["overall"]["score"] is not None and saved["job"]["title"] == "Data Analyst"
    assert any("heuristic" in c.value for c in at.caption)


def test_job_match_is_shown_next_to_the_interview(env):
    write_brief(env, job=dict(BRIEF["job"], score=52.6, gaps=["Linux", "SQL"]))
    at = answer_all(start(new_app()))
    value, delta = metric_values(at)["Job match (Agents 1-3)"]
    assert value == "53/100" and not delta
    assert any("Gaps for this job: Linux, SQL" in c.value for c in at.caption)


def test_very_short_answers_say_too_short_to_judge(env, monkeypatch):
    monkeypatch.setattr(interview_speech, "analyze_audio",
                        lambda path: dict(SPEECH, word_count=3, transcript="Yes I did"))
    write_brief(env)
    at = answer_all(start(new_app()))
    assert any("Question 1" in m and "too short to judge" in m for m in markdown(at))
    assert metric_values(at)["Pace"] == ("not measured", "not measured")


def test_a_failing_scorecard_still_shows_the_raw_numbers(env, monkeypatch):
    def broken(*args, **kwargs):
        raise scorecard.ScorecardError("the results were made from a different interview brief")
    # AppTest re-runs the page, which imports make_scorecard from the scorecard module
    monkeypatch.setattr(scorecard, "make_scorecard", broken)
    write_brief(env)
    at = answer_all(start(new_app()))
    assert not at.exception
    assert any("could not be built" in w.value for w in at.warning)
    assert [e.label for e in at.expander] == ["Raw numbers"]


def test_text_from_the_posting_is_escaped_in_the_scorecard(env):
    write_brief(env, job=dict(BRIEF["job"], gaps=["<b>Linux</b>"],
                              interview_focus=["[Linux](javascript:alert(1)) (asked for, not on the resume)"]))
    at = answer_all(start(new_app()))
    texts = markdown(at) + [c.value for c in at.caption]
    assert not any("<b>Linux</b>" in t for t in texts)                 # never rendered as HTML
    assert not any("](javascript" in t for t in texts)                 # never a live link


def test_starting_an_interview_removes_the_old_scorecard(env):
    write_brief(env)
    (env["out"] / "scorecard.json").write_text("{}", encoding="utf-8")
    start(new_app())
    assert not (env["out"] / "scorecard.json").exists()
