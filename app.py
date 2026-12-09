"""Detective Pip: Streamlit web app for the Developer Buddy assignment.

Run locally:  python -m streamlit run app.py
The model key is read on the server from st.secrets (or the environment), never from visitors.
"""
import html
import json
import os
import re
import time

import streamlit as st

from agent import (DEFAULT_MODEL, DEFAULT_TASK, MAX_MODEL_CALLS, MAX_TOOL_CALLS, SAVED_RUNS_DIR,
                   ModelUnavailable, make_model, run_buddy)
from tools import CASES

CACHE_TTL_S = 10 * 60
CASE_LABELS = {
    "calculator": "calculator",
    "task_counter": "task_counter",
    "average": "average (optional)",
}
STATUS = {
    "passed": ("Passed", "ok", "All supplied tests ran and passed."),
    "failed": ("Failed", "bad", "The tests ran and at least one supplied test failed."),
    "tool_error": ("Tool problem", "warn", "The test tool could not finish normally. This is not a confirmed bug."),
    "not_run": ("Not run", "muted", "The tests were not run in this session."),
}
STEP_LABEL = {"tool": "Tool call", "rejected": "Rejected", "final": "Final report",
              "error": "Error", "limit": "Stopped"}
ERROR_HELP = {
    "no_key": "No model key is configured on the server.",
    "quota": "The free model quota has been reached. Please wait a minute and try again.",
    "auth": "The server's model key was rejected. The app owner needs to fix the configuration.",
    "bad_model": "The configured model is not available. The app owner needs to update it.",
    "timeout": "The model took too long to respond. Please try again.",
    "unavailable": "The model service is currently unavailable. Please try again later.",
    "bad_case": "That case is not one of the bundled classroom examples.",
}

st.set_page_config(page_title="Detective Pip", layout="centered")

st.markdown("""
<style>
.block-container {padding-top: 2.5rem; padding-bottom: 4rem; max-width: 820px;}
h1 {font-weight: 650; letter-spacing: -0.02em; margin-bottom: 0.2rem;}
h3 {font-weight: 600; font-size: 1.05rem; margin-top: 1.6rem;}
.subtitle {color: #5b6270; font-size: 1.02rem; line-height: 1.55; margin-bottom: 0.4rem;}
.meta {color: #8a909c; font-size: 0.82rem;}
.section-label {font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
                color: #8a909c; margin: 1.8rem 0 0.6rem 0;}
.notice {border-left: 3px solid #c4c9d2; background: #f7f8fa; padding: 0.7rem 0.9rem;
         font-size: 0.92rem; color: #2f3440; margin: 0.8rem 0 1rem 0;}
.notice.live {border-left-color: #2f6f4f;}
.notice.replay {border-left-color: #b7791f; background: #fdf8ef;}
.notice.cache {border-left-color: #1f3a5f;}
.notice.error {border-left-color: #b42318; background: #fdf4f3;}
.step {border-top: 1px solid #e6e8ec; padding: 0.85rem 0 0.4rem 0;}
.step-head {display: flex; gap: 0.6rem; align-items: baseline; font-size: 0.93rem;}
.step-num {color: #8a909c; font-variant-numeric: tabular-nums; min-width: 1.4rem;}
.step-kind {font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #5b6270;}
.step-kind.rejected, .step-kind.error {color: #b42318;}
.step-kind.final {color: #2f6f4f;}
.step dl {display: grid; grid-template-columns: 6.5rem 1fr; gap: 0.25rem 0.8rem; margin: 0.45rem 0 0 2rem; font-size: 0.9rem;}
.step dt {color: #8a909c;}
.step dd {margin: 0; color: #2f3440;}
.pill {display: inline-block; font-size: 0.78rem; font-weight: 600; padding: 0.12rem 0.55rem; border-radius: 4px;}
.pill.ok {background: #e7f3ec; color: #2f6f4f;}
.pill.bad {background: #fbeae8; color: #b42318;}
.pill.warn {background: #fbf1df; color: #8a5a12;}
.pill.muted {background: #eef0f3; color: #5b6270;}
.kv {display: grid; grid-template-columns: 9rem 1fr; gap: 0.45rem 1rem; font-size: 0.93rem; margin-bottom: 0.6rem;}
.kv .k {color: #8a909c;}
.small {font-size: 0.8rem; color: #8a909c;}
code {font-size: 0.85em;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- config
def secret(name, default=None):
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:  # no secrets file locally
        pass
    return os.environ.get(name, default)


CONFIG = {
    "GEMINI_API_KEY": secret("GEMINI_API_KEY"),
    "GEMINI_MODEL": secret("GEMINI_MODEL", DEFAULT_MODEL),
    "FORCE_MODEL_OUTAGE": secret("FORCE_MODEL_OUTAGE", ""),
}
MODEL_NAME = CONFIG["GEMINI_MODEL"]
LIVE_OK = bool(CONFIG["GEMINI_API_KEY"]) and str(CONFIG["FORCE_MODEL_OUTAGE"]).lower() not in ("1", "true", "yes")


@st.cache_resource
def shared_cache():
    """Identical recent requests (same case, task, model) reuse a result to save free quota."""
    return {}


def load_saved_runs():
    runs = {}
    if SAVED_RUNS_DIR.exists():
        for path in sorted(SAVED_RUNS_DIR.glob("*.json")):
            try:
                runs[path.name] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
    return runs


def esc(text):
    """Escape HTML, then turn `code` spans into <code> tags.

    Only None counts as empty. (An earlier version used `text or ""`, which hid
    pytest exit code 0 on passing runs, so the page showed "exit code" with no number.)
    """
    text = "" if text is None else str(text)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(text))


def clear_result():
    for key in ("result", "result_kind", "cached_age"):
        st.session_state.pop(key, None)


def reset():
    clear_result()
    st.session_state["task"] = DEFAULT_TASK
    st.session_state["case"] = "calculator"


st.session_state.setdefault("task", DEFAULT_TASK)
st.session_state.setdefault("case", "calculator")


# ---------------------------------------------------------------- header
st.title("Detective Pip")
st.markdown(
    '<p class="subtitle">Detective Pip is a bug-detective assistant for beginner Python programmers. '
    "It reads a classroom example, runs its supplied tests with real tools, and explains what the actual "
    "results show in plain language.</p>"
    f'<p class="meta">Model: {html.escape(MODEL_NAME)} (Google Gemini) &middot; '
    f'Limit: {MAX_TOOL_CALLS} tool runs and {MAX_MODEL_CALLS} model calls per investigation &middot; '
    f'Live model: {"available" if LIVE_OK else "unavailable, use a saved replay"}</p>',
    unsafe_allow_html=True,
)

with st.expander("Terms used on this page"):
    st.markdown("""
**Requirement:** a written rule describing what the program should do, for example *divide(7, 2) must return 3.5*.

**Test:** a short program that checks one requirement: given these inputs, when the function runs, this result should happen.

**pytest:** the tool that runs the tests and reports which passed and which failed.

**Exit code:** the number pytest returns when it finishes. 0 means all tests passed, 1 means at least one test failed, and any other value means pytest itself had a problem.

**Assertion:** the line in a test that compares the actual result with the expected one, for example `assert actual == 3.5`.

**Tool call:** the model asks the app to run a tool. The app runs it and returns the real result to the model.

Pip can suggest a next step, but the developer decides the requirements, which changes are acceptable, and whether the evidence is convincing. Passing the supplied tests does not prove a program is correct in every situation.
""")

# ---------------------------------------------------------------- controls
st.markdown('<div class="section-label">Investigation</div>', unsafe_allow_html=True)
case_id = st.selectbox("Classroom example", list(CASES), key="case",
                       format_func=lambda c: CASE_LABELS.get(c, c), on_change=clear_result)
with st.expander("Written requirements for this example", expanded=False):
    st.markdown("\n".join(f"- {r}" for r in CASES[case_id]["rules"]))

task = st.text_area("Request", key="task", height=90, max_chars=1000,
                    help="Edit this to change what Pip focuses on, for example: Suggest one next test I could write.")

c1, c2, c3 = st.columns([1.2, 1, 3])
run_clicked = c1.button("Run my buddy", type="primary", use_container_width=True)
c2.button("Reset", on_click=reset, use_container_width=True)
use_cache = c3.checkbox(
    "Save quota: reuse my last identical run", value=False, key="use_cache",
    help="Off by default, so every click is a fresh live run. When ticked, the same case and request "
         "within 10 minutes shows the earlier live result instead of calling the model again. "
         "A reused result is always labelled 'Reused result, not a new run'.")

with st.expander("Replay a saved run"):
    st.caption("For use during a model outage. A replay shows an earlier recorded run; it is labelled as such "
               "and nothing is executed.")
    saved = load_saved_runs()
    if saved:
        r1, r2 = st.columns([3, 1])
        choice = r1.selectbox("Saved run", list(saved), format_func=lambda n: n.replace(".json", ""),
                              label_visibility="collapsed")
        if r2.button("Show replay", use_container_width=True):
            st.session_state["result"] = saved[choice]
            st.session_state["result_kind"] = "replay"
    else:
        st.write("No saved runs are available.")


# ---------------------------------------------------------------- run
if run_clicked:
    clear_result()
    key = (case_id, task.strip(), MODEL_NAME)
    cache = shared_cache()
    hit = cache.get(key)
    if use_cache and hit and time.time() - hit[0] < CACHE_TTL_S and hit[1]["outcome"] == "completed":
        st.session_state.update(result=hit[1], result_kind="cache", cached_age=int(time.time() - hit[0]))
    else:
        try:
            model = make_model(CONFIG)
        except ModelUnavailable as err:
            st.session_state.update(result_kind="live", result={
                "mode": "live", "case_id": case_id, "task": task, "model": MODEL_NAME, "outcome": "error",
                "error": {"kind": err.kind, "message": err.message},
                "steps": [], "evidence": {}, "report": None, "warnings": []})
        else:
            with st.status(f"Investigating {case_id}...", expanded=True) as box:
                result = run_buddy(case_id, task, model,
                                   on_step=lambda s: box.write(f"{s['n']}. {s['action']}: {s['result_summary']}"))
                done = result["outcome"] == "completed"
                box.update(label="Investigation complete" if done else "Investigation stopped",
                           state="complete" if done else "error", expanded=False)
            st.session_state.update(result=result, result_kind="live")
            if done:
                cache[key] = (time.time(), result)


# ---------------------------------------------------------------- results
def notice(kind, body):
    st.markdown(f'<div class="notice {kind}">{body}</div>', unsafe_allow_html=True)


def render_step(step):
    kind = step.get("type", "tool")
    target = f" on <code>{esc(step['case_id'])}</code>" if step.get("case_id") else ""
    st.markdown(f"""
<div class="step">
  <div class="step-head"><span class="step-num">{step['n']}</span>
    <span class="step-kind {kind}">{STEP_LABEL.get(kind, kind)}</span>
    <span><code>{esc(step.get('action'))}</code>{target}</span></div>
  <dl>
    <dt>Reason</dt><dd>{esc(step.get('reason')) or '&mdash;'}</dd>
    <dt>Result</dt><dd>{esc(step.get('result_summary'))}</dd>
    <dt>Next</dt><dd>{esc(step.get('next')) or '&mdash;'}</dd>
  </dl>
</div>""", unsafe_allow_html=True)
    raw = step.get("raw")
    if raw is None:
        return
    with st.expander("Show raw tool output"):
        if isinstance(raw, dict) and "source_code" in raw:
            st.caption("Source code")
            st.code(raw["source_code"], language="python")
            st.caption("Supplied tests")
            st.code(raw["test_code"], language="python")
        elif isinstance(raw, dict):
            st.code(f"$ {raw.get('command', '')}\nexit code: {raw.get('exit_code')}\n\n{raw.get('output', '')}",
                    language="text")
        else:
            st.code(str(raw), language="text")


result = st.session_state.get("result")
kind = st.session_state.get("result_kind")

if result:
    st.divider()
    if kind == "replay":
        notice("replay", f"<b>Saved replay. This is not a fresh run.</b> Recorded {esc(result.get('started_at', 'earlier'))} "
                         f"with {esc(result.get('model', 'unknown model'))}. Nothing was executed just now.")
    elif kind == "cache":
        age_min = st.session_state.get("cached_age", 0) // 60
        age_txt = "less than a minute" if age_min < 1 else f"{age_min} min"
        notice("cache", f"<b>Reused result, not a new run.</b> This identical request was run live "
                        f"{age_txt} ago ({esc(result.get('started_at', ''))}). Nothing was executed just now. "
                        "To run it fresh, untick <i>Save quota: reuse my last identical run</i> and click "
                        "<b>Run my buddy</b> again.")
    elif result.get("outcome") == "error":
        err = result.get("error") or {}
        notice("error", f"<b>The live run could not be completed.</b> {esc(ERROR_HELP.get(err.get('kind'), 'An unexpected error occurred.'))}"
                        f"<br><span class='small'>Details: {esc(err.get('message', ''))}</span><br>"
                        "No result has been generated. A clearly labelled earlier run is available under "
                        "<i>Replay a saved run</i>.")
    else:
        notice("live", f"<b>Live run</b> on <code>{esc(result['case_id'])}</code> &middot; {esc(result.get('started_at', ''))} "
                       f"&middot; {result.get('tool_calls', 0)} tool runs, {result.get('model_calls', 0)} model calls")

    st.markdown(f'<p class="small">Request: {esc(result.get("task", ""))}</p>', unsafe_allow_html=True)

    if result.get("steps"):
        st.markdown('<div class="section-label">Activity trace</div>', unsafe_allow_html=True)
        for step in result["steps"]:
            render_step(step)

    report = result.get("report")
    if report:
        status = report.get("observed_status", report.get("test_status"))
        label, tone, meaning = STATUS.get(status, STATUS["not_run"])
        checks = (result.get("evidence") or {}).get("run_checks") or {}
        req_note = "quoted from the requirements" if report.get("requirement_verified") else "paraphrased; compare with the written requirements"

        st.markdown('<div class="section-label">Observed evidence</div>', unsafe_allow_html=True)
        st.markdown(f"""
<div class="kv">
  <div class="k">Case</div><div><code>{esc(result['case_id'])}</code></div>
  <div class="k">Requirement</div><div>{esc(report.get('relevant_requirement'))}<br><span class="small">{req_note}</span></div>
  <div class="k">Test status</div><div><span class="pill {tone}">{label}</span>&nbsp; {meaning}</div>
  <div class="k">Command</div><div><code>{esc(checks.get('command', 'not run'))}</code> &middot; exit code {esc(checks.get('exit_code', '-'))}</div>
</div>""", unsafe_allow_html=True)
        st.caption("Test output excerpt" + ("" if report.get("excerpt_verified") else " (selected by the app from the real output)"))
        st.code(report.get("output_excerpt", ""), language="text")
        for w in result.get("warnings", []):
            st.warning("Evidence check: " + w)

        st.markdown('<div class="section-label">Interpretation and suggestions</div>', unsafe_allow_html=True)
        if result.get("report_source") == "controller":
            st.caption("The model did not finish this run, so this section was produced by the app from raw evidence only.")
        else:
            st.caption("Pip's explanation of the evidence. Suggestions are for the developer to judge; they are not facts.")
        st.markdown(f"**Finding.** {report.get('most_important_finding')}")
        st.markdown(f"**Explanation.** {report.get('beginner_explanation')}")
        st.markdown(f"**Suggested next step.** {report.get('suggested_next_step')}")
        st.markdown(f"**Limitation.** {report.get('limitation')}")

    if kind == "live" and result.get("steps"):
        st.download_button("Download this run (JSON)", json.dumps(result, indent=2),
                           file_name=f"{result['case_id']}_run.json", mime="application/json")
