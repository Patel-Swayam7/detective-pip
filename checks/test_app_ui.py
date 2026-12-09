"""Headless checks of the Streamlit app (no browser and no API key needed).

Run with:  python -m pytest -q checks/test_app_ui.py

A scripted stand-in model drives the real inspect_case and run_checks tools, so the
UI flow (case switching, Reset, error messages, replay labels) can be tested offline.
These are not live-model runs.
"""
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import agent

APP = str(Path(__file__).resolve().parent.parent / "app.py")


class ScriptedModel:
    """inspect_case -> run_checks -> final_answer, reporting the status it actually observed."""

    name = "scripted-offline"

    def generate(self, system, messages):
        case = messages[0]["text"].split("Selected case_id: ")[1].split("\n")[0].strip()
        turn = sum(1 for m in messages if m["role"] == "model")
        if turn == 0:
            return json.dumps({"action": "inspect_case", "case_id": case, "reason": "read the rules"})
        if turn == 1:
            return json.dumps({"action": "run_checks", "case_id": case, "reason": "get test evidence"})
        obs = json.loads(messages[-1]["text"].split(":\n", 1)[1].rsplit("\n\nEvidence collected", 1)[0])
        return json.dumps({"action": "final_answer", "reason": "both tools ran", "report": {
            "relevant_requirement": agent.CASES[case]["rules"][1],
            "test_status": obs["observed_status"],
            "output_excerpt": obs["output"].strip().splitlines()[-1],
            "most_important_finding": "f", "beginner_explanation": "b",
            "suggested_next_step": "s", "limitation": "l"}})


def page_text(at):
    return "\n".join(str(x.value) for x in [*at.markdown, *at.code, *at.warning])


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()


def start(monkeypatch, scripted=True, **secrets):
    if scripted:
        monkeypatch.setattr(agent, "make_model", lambda cfg: ScriptedModel())
    at = AppTest.from_file(APP, default_timeout=60)
    for k, v in secrets.items():
        at.secrets[k] = v
    at.run()
    return at  # result reuse is off by default, so every click is a fresh run


def test_two_cases_and_reset(monkeypatch):
    at = start(monkeypatch, GEMINI_API_KEY="unused")

    click(at, "Run my buddy")
    first = at.session_state["result"]
    assert first["case_id"] == "calculator"
    assert "Failed" in page_text(at) and "1 failed, 6 passed" in page_text(at)

    # Selecting another case must clear the old result before anything runs.
    at.selectbox(key="case").select("task_counter").run()
    assert "result" not in at.session_state

    click(at, "Run my buddy")
    second = at.session_state["result"]
    assert second["case_id"] == "task_counter"
    assert "3 passed" in second["evidence"]["run_checks"]["output"]
    assert "test_fractional_division" not in page_text(at)  # no calculator evidence carried over
    assert "exit code 0</div>" in page_text(at)  # evidence row shows a zero exit code, not a blank

    at.text_area(key="task").input("Suggest one next test I could write.").run()
    click(at, "Reset")
    assert "result" not in at.session_state
    assert at.session_state["case"] == "calculator"
    assert at.session_state["task"] == agent.DEFAULT_TASK


def test_forced_outage_is_reported_honestly(monkeypatch):
    at = start(monkeypatch, scripted=False, GEMINI_API_KEY="unused", FORCE_MODEL_OUTAGE="true")
    assert "unavailable, use a saved replay" in page_text(at)
    click(at, "Run my buddy")
    result = at.session_state["result"]
    assert result["outcome"] == "error"
    assert result["report"]["test_status"] == "not_run"  # nothing claimed about the tests
    assert "could not be completed" in page_text(at)


def test_missing_key_gives_error_not_a_report(monkeypatch):
    at = start(monkeypatch, scripted=False)
    click(at, "Run my buddy")
    result = at.session_state["result"]
    assert result["error"]["kind"] == "no_key"
    assert result["report"] is None


def test_replay_is_labelled(monkeypatch):
    at = start(monkeypatch, scripted=False)
    click(at, "Show replay")
    assert at.session_state["result_kind"] == "replay"
    assert "Saved replay. This is not a fresh run." in page_text(at)


def test_reuse_is_off_by_default_and_labelled_when_on(monkeypatch):
    calls = []

    class CountingModel(ScriptedModel):
        def generate(self, system, messages):
            calls.append(1)
            return super().generate(system, messages)

    monkeypatch.setattr(agent, "make_model", lambda cfg: CountingModel())
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["GEMINI_API_KEY"] = "unused"
    at.run()

    box = at.checkbox(key="use_cache")
    assert box.label == "Save quota: reuse my last identical run"
    assert box.value is False  # every click is a fresh live run by default

    # Off: two identical clicks are two live runs, never labelled as reused.
    click(at, "Run my buddy")
    click(at, "Run my buddy")
    assert at.session_state["result_kind"] == "live"
    assert len(calls) == 6  # 3 model calls per run
    assert "Reused result" not in page_text(at)

    # On: the identical request reuses the last live run and says nothing was executed.
    at.checkbox(key="use_cache").check().run()
    click(at, "Run my buddy")
    assert at.session_state["result_kind"] == "cache"
    assert len(calls) == 6  # no new model calls
    text = page_text(at)
    assert "Reused result, not a new run." in text
    assert "Nothing was executed just now" in text
