"""Controller checks that use a scripted fake model (no API key needed).

Run with:  python -m pytest -q checks/test_agent_loop.py
These do not touch the supplied cases or tests in tests/.
"""
import json

from agent import ModelUnavailable, run_buddy


class ScriptedModel:
    """Returns pre-written replies in order and records what it was sent."""

    name = "scripted-fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def generate(self, system, messages):
        self.seen.append([m["text"] for m in messages])
        if not self.replies:
            raise AssertionError("model called more times than scripted")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)


def tool(name, case, reason="test"):
    return {"action": name, "case_id": case, "reason": reason}


def final(status, excerpt, requirement="divide(7, 2) must return 3.5; divide(8, 2) must return 4."):
    return {"action": "final_answer", "reason": "both tools ran", "report": {
        "relevant_requirement": requirement, "test_status": status, "output_excerpt": excerpt,
        "most_important_finding": "f", "beginner_explanation": "b",
        "suggested_next_step": "s", "limitation": "l"}}


def test_calculator_normal_flow_reports_real_failure():
    model = ScriptedModel([tool("inspect_case", "calculator"), tool("run_checks", "calculator"),
                           final("failed", "FAILED tests/test_calculator.py::test_fractional_division")])
    run = run_buddy("calculator", "", model)
    assert run["outcome"] == "completed"
    assert run["tool_calls"] == 2 and run["model_calls"] == 3
    assert run["report"]["observed_status"] == "failed"
    assert run["report"]["excerpt_verified"] and run["report"]["requirement_verified"]
    # The observation (real pytest output) reached the model before its final answer.
    assert "test_fractional_division" in model.seen[2][-1]
    assert run["warnings"] == []


def test_task_counter_passes():
    model = ScriptedModel([tool("inspect_case", "task_counter"), tool("run_checks", "task_counter"),
                           final("passed", "3 passed", "Return zero for an empty list.")])
    run = run_buddy("task_counter", "", model)
    assert run["report"]["observed_status"] == "passed" and run["warnings"] == []


def test_final_answer_before_evidence_is_rejected():
    model = ScriptedModel([final("passed", "x"), tool("inspect_case", "calculator"),
                           tool("run_checks", "calculator"), final("failed", "zzz not in output")])
    run = run_buddy("calculator", "", model)
    assert run["steps"][0]["type"] == "rejected"
    assert run["outcome"] == "completed"
    # A made-up excerpt is replaced by real output.
    assert not run["report"]["excerpt_verified"]
    assert "FAILED" in run["report"]["output_excerpt"]


def test_wrong_status_claim_is_flagged():
    model = ScriptedModel([tool("inspect_case", "calculator"), tool("run_checks", "calculator"),
                           final("passed", "1 failed")])
    run = run_buddy("calculator", "", model)
    assert run["report"]["observed_status"] == "failed"
    assert any("real run_checks result was 'failed'" in w for w in run["warnings"])


def test_malformed_unknown_and_wrong_case_are_rejected():
    model = ScriptedModel(["not json at all", tool("delete_files", "calculator"),
                           tool("inspect_case", "task_counter"), tool("inspect_case", "nope"),
                           tool("inspect_case", "calculator")])
    run = run_buddy("calculator", "", model)
    assert [s["type"] for s in run["steps"][:4]] == ["rejected"] * 4
    assert run["model_calls"] == 5 and run["outcome"] == "stopped_at_limit"
    assert run["report_source"] == "controller"


def test_loop_is_bounded():
    model = ScriptedModel([tool("run_checks", "calculator")] * 5)
    run = run_buddy("calculator", "", model)
    assert run["tool_calls"] == 4 and run["model_calls"] == 5
    assert run["outcome"] == "stopped_at_limit"
    assert run["report"]["observed_status"] == "failed"   # real evidence, no model claim


def test_model_unavailable_is_reported_honestly():
    model = ScriptedModel([tool("inspect_case", "calculator"),
                           ModelUnavailable("quota", "quota reached")])
    run = run_buddy("calculator", "", model)
    assert run["outcome"] == "error" and run["error"]["kind"] == "quota"
    assert run["report"]["observed_status"] == "not_run"   # never claims tests passed


def test_unsupported_case():
    run = run_buddy("rm -rf", "", ScriptedModel([]))
    assert run["outcome"] == "error" and run["error"]["kind"] == "bad_case"
