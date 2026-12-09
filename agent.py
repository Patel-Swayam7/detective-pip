"""Detective Pip: a bounded, tool-using agent loop.

The language model only CHOOSES actions (as small JSON objects). This controller
validates each action, runs the real supplied tool from tools.py, records the
actual result, and sends that observation back to the model before it may
write a final report.

Limits per run: at most MAX_TOOL_CALLS tool executions and MAX_MODEL_CALLS
model calls. A normal investigation cannot finish until both inspect_case and
run_checks have run for the selected case.

Command-line use (needs GEMINI_API_KEY in the environment or in
.streamlit/secrets.toml):
    python agent.py calculator
    python agent.py task_counter --save     # also saves a replay file
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import sys
from pathlib import Path

from tools import CASES, TOOL_DESCRIPTIONS, inspect_case, run_checks

ROOT = Path(__file__).resolve().parent
SYSTEM_PROMPT = (ROOT / "system_prompt.txt").read_text(encoding="utf-8")
SAVED_RUNS_DIR = ROOT / "saved_runs"

MAX_MODEL_CALLS = 5
MAX_TOOL_CALLS = 4
MAX_TASK_CHARS = 1000
DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_TASK = "Investigate this program and explain the most important result to a beginner."

TOOLS = {"inspect_case": inspect_case, "run_checks": run_checks}
REQUIRED_EVIDENCE = ("inspect_case", "run_checks")
VALID_STATUSES = ("passed", "failed", "tool_error")
REPORT_FIELDS = (
    "relevant_requirement",
    "test_status",
    "output_excerpt",
    "most_important_finding",
    "beginner_explanation",
    "suggested_next_step",
    "limitation",
)


# --------------------------------------------------------------------------
# Model access
# --------------------------------------------------------------------------
class ModelUnavailable(Exception):
    """The model service could not be used. `kind` lets the UI pick a helpful message."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


def _classify_api_error(err) -> ModelUnavailable:
    code = getattr(err, "code", None)
    text = str(err)
    if code == 429 or "RESOURCE_EXHAUSTED" in text:
        return ModelUnavailable(
            "quota",
            "The free model quota or rate limit was reached (HTTP 429). "
            "Wait a minute and try again, or use 'Replay a saved run'.",
        )
    if code in (401, 403) or "API key not valid" in text or "API_KEY_INVALID" in text:
        return ModelUnavailable(
            "auth", "The app's model key was rejected by the provider (owner configuration problem)."
        )
    if code == 404:
        return ModelUnavailable(
            "bad_model", "The configured model name was not found. The app owner should check GEMINI_MODEL."
        )
    if code is not None and code >= 500:
        return ModelUnavailable("unavailable", f"The model service is temporarily unavailable (HTTP {code}).")
    return ModelUnavailable("unavailable", f"The model service returned an error (HTTP {code}).")


class GeminiModel:
    """Thin wrapper around the Google Gemini Developer API (google-genai SDK)."""

    def __init__(self, api_key: str | None, model_name: str = DEFAULT_MODEL, timeout_s: int = 60):
        if not api_key:
            raise ModelUnavailable(
                "no_key", "No model key is configured on the server, so a live run is not possible right now."
            )
        from google import genai
        from google.genai import types

        self.name = model_name
        self._types = types
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_s * 1000))

    def generate(self, system: str, messages: list[dict]) -> str:
        from google.genai import errors

        contents = [{"role": m["role"], "parts": [{"text": m["text"]}]} for m in messages]
        config = self._types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.2,
            response_mime_type="application/json",
        )
        try:
            response = self._client.models.generate_content(model=self.name, contents=contents, config=config)
        except errors.APIError as err:
            raise _classify_api_error(err) from err
        except Exception as err:  # network problems, timeouts, DNS, ...
            if "timeout" in type(err).__name__.lower() or "timed out" in str(err).lower():
                raise ModelUnavailable("timeout", "The model service did not answer in time.") from err
            raise ModelUnavailable(
                "unavailable", f"Could not reach the model service ({type(err).__name__})."
            ) from err
        return response.text or ""


class OutageModel:
    """Used when FORCE_MODEL_OUTAGE is set: simulates an unavailable service for testing."""

    name = "simulated-outage"

    def generate(self, system, messages):
        raise ModelUnavailable("unavailable", "Simulated outage: the model service is switched off for testing.")


# --------------------------------------------------------------------------
# Helpers for reading tool results
# --------------------------------------------------------------------------
def interpret_checks(result: dict) -> tuple[str, str]:
    """Turn a run_checks result into (status, plain-language note). Never guesses."""
    status = result.get("status")
    code = result.get("exit_code")
    if status == "passed":
        return "passed", "pytest exit code 0: every supplied test ran and passed."
    if status == "timeout":
        return "tool_error", "The test run timed out, so no pass/fail conclusion can be drawn about the program."
    if code == 1:
        return "failed", "pytest exit code 1: the tests ran and at least one supplied test failed."
    return "tool_error", (
        f"pytest exit code {code}: pytest could not complete a normal test run "
        "(for example a collection, import, or usage error). This is not by itself a confirmed failing test."
    )


def _counts(output: str) -> dict:
    counts = {}
    for word in ("passed", "failed", "error", "errors"):
        m = re.search(rf"(\d+) {word}\b", output)
        if m:
            counts[word.rstrip("s")] = counts.get(word.rstrip("s"), 0) + int(m.group(1))
    return counts


def failing_tests(output: str) -> list[str]:
    return [m.split("::")[-1] for m in re.findall(r"^FAILED (\S+)", output, flags=re.M)]


def controller_excerpt(output: str, max_lines: int = 8) -> str:
    """A short excerpt chosen by code (not the model): failure lines plus the summary line."""
    lines = [ln.rstrip() for ln in output.splitlines() if ln.strip()]
    keep = [ln for ln in lines if re.search(r"^E\s|^FAILED|assert|Error", ln)]
    summary = [ln for ln in lines if re.search(r"\d+ (passed|failed)", ln)]
    picked = (keep[: max_lines - 1] + summary[-1:]) if keep else lines[-3:]
    return "\n".join(picked[:max_lines])


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def summarize_tool_result(tool: str, result: dict) -> str:
    if tool == "inspect_case":
        tests = re.findall(r"^def (test_\w+)", result.get("test_code", ""), flags=re.M)
        src_lines = len(result.get("source_code", "").splitlines())
        return (
            f"Read {len(result.get('requirements', []))} written requirements, "
            f"{src_lines} lines of source code, and {len(tests)} supplied tests ({', '.join(tests)})."
        )
    status, note = interpret_checks(result)
    output = result.get("output", "")
    counts = _counts(output)
    count_txt = ", ".join(f"{n} {w}" for w, n in counts.items()) or "no test counts found"
    text = f"Status: {status.upper()} ({count_txt}). {note}"
    failed = failing_tests(output)
    if failed:
        text += f" Failing test(s): {', '.join(failed)}."
    return text


def _describe_decision(action: dict) -> str:
    name = action.get("action")
    if name in TOOLS:
        return f"Pip chose `{name}`: {action.get('reason', '(no reason given)')}"
    if name == "final_answer":
        return f"Pip wrote the final report: {action.get('reason', '(no reason given)')}"
    return f"Pip replied with an unusable action ({name!r})."


def parse_action(text: str) -> dict:
    """Extract one JSON object from the model reply. Raises ValueError if malformed."""
    if not text or not text.strip():
        raise ValueError("the reply was empty")
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("no JSON object found in the reply")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as err:
        raise ValueError(f"invalid JSON ({err.msg})") from err
    if not isinstance(data, dict):
        raise ValueError("the JSON was not an object")
    return data


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# --------------------------------------------------------------------------
# The bounded agent loop
# --------------------------------------------------------------------------
def run_buddy(case_id: str, task: str, model, on_step=None,
              max_model_calls: int = MAX_MODEL_CALLS, max_tool_calls: int = MAX_TOOL_CALLS) -> dict:
    """Run one investigation. Always returns a JSON-serialisable result dict; never raises for normal failures."""
    task = (task or "").strip()[:MAX_TASK_CHARS] or DEFAULT_TASK
    run = {
        "mode": "live",
        "buddy": "Detective Pip",
        "case_id": case_id,
        "task": task,
        "model": getattr(model, "name", "unknown"),
        "started_at": _now(),
        "limits": {"max_model_calls": max_model_calls, "max_tool_calls": max_tool_calls},
        "model_calls": 0,
        "tool_calls": 0,
        "steps": [],
        "evidence": {},
        "report": None,
        "report_source": None,
        "warnings": [],
        "outcome": None,
        "error": None,
    }

    def add_step(step: dict):
        step["n"] = len(run["steps"]) + 1
        step.setdefault("next", "")
        run["steps"].append(step)
        if on_step:
            on_step(step)

    def set_previous_next(text: str):
        if run["steps"] and not run["steps"][-1].get("next"):
            run["steps"][-1]["next"] = text

    if case_id not in CASES:
        run["outcome"] = "error"
        run["error"] = {"kind": "bad_case", "message": f"Unsupported case '{case_id}'. Choose one of: {', '.join(CASES)}."}
        return run

    messages = [{
        "role": "user",
        "text": (
            f"Selected case_id: {case_id}\n"
            f"User request: {json.dumps(task)}\n\n"
            f"Tool descriptions:\n{json.dumps(TOOL_DESCRIPTIONS, indent=1)}\n\n"
            f"Limits: at most {max_tool_calls} tool executions and {max_model_calls} model calls "
            f"(this is model call 1). You must call inspect_case and run_checks for '{case_id}' "
            "before final_answer. Reply with exactly one JSON action."
        ),
    }]

    while run["model_calls"] < max_model_calls:
        run["model_calls"] += 1
        call_no = run["model_calls"]
        try:
            reply = model.generate(SYSTEM_PROMPT, messages)
        except ModelUnavailable as err:
            set_previous_next("Stopped: the model service became unavailable.")
            add_step({"type": "error", "action": "model call failed", "reason": err.message,
                      "result_summary": "No answer from the model. No conclusion was invented.",
                      "next": "Run ended with an error message."})
            run["outcome"] = "error"
            run["error"] = {"kind": err.kind, "message": err.message}
            break
        messages.append({"role": "model", "text": reply})

        def reject(why: str, label: str, action: dict | None = None):
            set_previous_next(f"Pip's next reply was rejected: {why}")
            add_step({"type": "rejected", "action": label,
                      "case_id": (action or {}).get("case_id"),
                      "reason": (action or {}).get("reason", ""),
                      "result_summary": f"Controller rejected this: {why}",
                      "raw": reply[:2000]})
            messages.append({"role": "user", "text": (
                f"CONTROLLER: your last reply was rejected because {why}. "
                f"Model calls used: {call_no}/{max_model_calls}. Reply with exactly one valid JSON action.")})

        # 1. Parse
        try:
            action = parse_action(reply)
        except ValueError as err:
            reject(f"it was malformed ({err})", "malformed reply")
            continue

        name = action.get("action")
        set_previous_next(_describe_decision(action))

        # 2. Final answer?
        if name == "final_answer":
            missing = [t for t in REQUIRED_EVIDENCE if t not in run["evidence"]]
            if missing:
                reject(f"a final answer needs evidence from {' and '.join(missing)} first", "final_answer (too early)", action)
                continue
            report = action.get("report")
            if not isinstance(report, dict):
                reject("final_answer must include a 'report' object", "final_answer (no report)", action)
                continue
            run["report"] = _check_report(report, run)
            run["report_source"] = "model"
            add_step({"type": "final", "action": "final_answer", "reason": action.get("reason", ""),
                      "result_summary": "Report checked by the controller against the real tool results.",
                      "next": "Report shown below."})
            run["outcome"] = "completed"
            break

        # 3. Tool request: validate tool name and case
        if name not in TOOLS:
            reject(f"'{name}' is not an available tool (use inspect_case, run_checks, or final_answer)", f"unknown action {name!r}", action)
            continue
        requested_case = action.get("case_id")
        if requested_case not in CASES:
            reject(f"case_id {requested_case!r} is not a supported case", name, action)
            continue
        if requested_case != case_id:
            reject(f"only the selected case '{case_id}' may be investigated in this run", name, action)
            continue
        if run["tool_calls"] >= max_tool_calls:
            reject(f"the tool limit ({max_tool_calls}) is used up; give final_answer now", name, action)
            continue

        # 4. Execute the real tool and record the actual result
        run["tool_calls"] += 1
        try:
            result = TOOLS[name](case_id)
        except Exception as err:  # the tool itself failed to start
            result = {"case_id": case_id, "status": "tool_error",
                      "output": f"The tool could not run: {type(err).__name__}: {err}"}
        run["evidence"][name] = result
        observation = dict(result)
        if name == "run_checks":
            status, note = interpret_checks(result)
            observation["controller_note"] = note
            observation["observed_status"] = status
        add_step({"type": "tool", "action": name, "case_id": case_id, "reason": action.get("reason", ""),
                  "result_summary": summarize_tool_result(name, result), "raw": result})

        # 5. Send the observation back to the model
        have = [t for t in REQUIRED_EVIDENCE if t in run["evidence"]]
        missing = [t for t in REQUIRED_EVIDENCE if t not in run["evidence"]]
        last_call = run["model_calls"] + 1 >= max_model_calls
        messages.append({"role": "user", "text": (
            f"OBSERVATION from {name}('{case_id}') "
            f"[tool call {run['tool_calls']}/{max_tool_calls}, model calls used {call_no}/{max_model_calls}]:\n"
            f"{json.dumps(observation, indent=1)}\n\n"
            f"Evidence collected: {', '.join(have) or 'none'}. Still required: {', '.join(missing) or 'nothing'}.\n"
            + ("This is your LAST model call: reply with final_answer if the evidence allows.\n" if last_call else "")
            + "Reply with exactly one JSON action.")})

    if run["outcome"] is None:
        run["outcome"] = "stopped_at_limit"
        set_previous_next(f"Stopped: the limit of {max_model_calls} model calls was reached.")
        add_step({"type": "limit", "action": "stopped", "reason": "Bounded loop limit reached.",
                  "result_summary": "The controller stopped the run and shows only the raw evidence collected.",
                  "next": "Fallback report shown below (no model interpretation)."})

    if run["report"] is None:
        run["report"] = _fallback_report(run)
        run["report_source"] = "controller"
    run["finished_at"] = _now()
    return run


def _check_report(report: dict, run: dict) -> dict:
    """Compare the model's report with the real evidence. The evidence always wins."""
    checked = {k: str(report.get(k) or "").strip() for k in REPORT_FIELDS}
    for k in REPORT_FIELDS:
        if not checked[k]:
            checked[k] = "(Pip did not provide this.)"
            run["warnings"].append(f"The report was missing '{k}'.")

    checks = run["evidence"]["run_checks"]
    real_status, _ = interpret_checks(checks)
    claimed = checked["test_status"].lower()
    checked["observed_status"] = real_status
    if claimed != real_status:
        run["warnings"].append(
            f"Pip's report said the status was '{claimed}', but the real run_checks result was "
            f"'{real_status}'. The real result is shown; trust the evidence, not the wording.")

    output = checks.get("output", "")
    excerpt_ok = all(_norm(line) in _norm(output) for line in checked["output_excerpt"].splitlines() if line.strip())
    checked["excerpt_verified"] = excerpt_ok
    if not excerpt_ok:
        run["warnings"].append(
            "Pip's output excerpt did not match the real pytest output word for word, "
            "so the controller replaced it with lines copied from the actual output.")
        checked["output_excerpt"] = controller_excerpt(output)

    rules = run["evidence"]["inspect_case"].get("requirements", [])
    req = _norm(checked["relevant_requirement"]).strip('"').lower()
    checked["requirement_verified"] = any(req and (req in _norm(r).lower() or _norm(r).lower() in req) for r in rules)
    return checked


def _fallback_report(run: dict) -> dict:
    """Used when the model never produced a valid report. Contains only real evidence."""
    checks = run["evidence"].get("run_checks")
    if checks:
        status, note = interpret_checks(checks)
        excerpt = controller_excerpt(checks.get("output", ""))
    else:
        status, note, excerpt = "not_run", "The supplied tests were not run in this session.", "(no test output)"
    return {
        "relevant_requirement": "(see the requirements list)",
        "test_status": status,
        "observed_status": status,
        "output_excerpt": excerpt,
        "excerpt_verified": bool(checks),
        "requirement_verified": False,
        "most_important_finding": (
            "No model interpretation is available for this run. " + note
        ),
        "beginner_explanation": "Pip could not finish the explanation, so only the raw evidence collected is shown.",
        "suggested_next_step": "Try the run again in a minute, or use 'Replay a saved run' to see a complete earlier example.",
        "limitation": "This fallback contains no reasoning: it only repeats what the tools returned.",
    }


# --------------------------------------------------------------------------
# Configuration + command line
# --------------------------------------------------------------------------
def load_local_config() -> dict:
    """Read settings from environment variables, then .streamlit/secrets.toml (local use only)."""
    cfg = {}
    path = ROOT / ".streamlit" / "secrets.toml"
    if path.exists():
        import tomllib
        cfg.update(tomllib.loads(path.read_text(encoding="utf-8")))
    for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "FORCE_MODEL_OUTAGE"):
        if os.environ.get(key):
            cfg[key] = os.environ[key]
    return cfg


def make_model(cfg: dict):
    if str(cfg.get("FORCE_MODEL_OUTAGE", "")).lower() in ("1", "true", "yes"):
        return OutageModel()
    return GeminiModel(cfg.get("GEMINI_API_KEY"), cfg.get("GEMINI_MODEL") or DEFAULT_MODEL)


def save_run(run: dict, label: str | None = None) -> Path:
    SAVED_RUNS_DIR.mkdir(exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = SAVED_RUNS_DIR / f"{label or run['case_id']}_{stamp}.json"
    path.write_text(json.dumps(run, indent=2), encoding="utf-8")
    return path


def _main(argv):
    if not argv or argv[0] not in CASES:
        print(f"Usage: python agent.py <{'|'.join(CASES)}> [--save] [\"task text\"]")
        return 2
    case_id = argv[0]
    task = next((a for a in argv[1:] if not a.startswith("--")), DEFAULT_TASK)
    try:
        model = make_model(load_local_config())
    except ModelUnavailable as err:
        print("Model unavailable:", err.message)
        return 1
    run = run_buddy(case_id, task, model,
                    on_step=lambda s: print(f"[{s['n']}] {s['action']}: {s.get('reason', '')}\n    -> {s['result_summary']}"))
    print("\nOutcome:", run["outcome"], "| model calls:", run["model_calls"], "| tool calls:", run["tool_calls"])
    print(json.dumps(run["report"], indent=2))
    for w in run["warnings"]:
        print("WARNING:", w)
    if "--save" in argv:
        print("Saved replay:", save_run(run))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
