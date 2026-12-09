# Detective Pip

**Live app:** https://detective-pip.streamlit.app/

Pick a classroom example, keep or edit the request, and click **Run my buddy**. Pip reads the example, runs its tests, and explains what the real test results mean in plain language. If the app has been asleep, click "Yes, get this app back up!" and wait about a minute.

Detective Pip is a Bug Detective for beginner Python programmers. It doesn't guess and it doesn't fix code: it collects evidence with two real tools and then explains that evidence.

## What happens when you click Run my buddy

1. The app sends Gemini the selected case, your request, the system prompt and the two tool descriptions.
2. Gemini replies with one JSON action: `inspect_case`, `run_checks` or `final_answer`.
3. The app validates the action. Unknown tools, a different case ID, malformed JSON or a final answer that comes too early are rejected, and the model is told why.
4. The app runs the real tool and records the actual result.
5. The result goes back to Gemini as an observation, and it picks the next action.
6. When Gemini sends `final_answer`, the app checks the report against the real evidence before showing it.

Every run is limited to **4 tool executions and 5 model calls**. A final answer is only accepted after both `inspect_case` and `run_checks` have run for the selected case.

### Checking the model's report

The model writes the explanation, but the test result itself always comes from the tool:

- The test status shown on the page comes from the real pytest exit code, not from the model's wording. If the model claims a different status, the page shows a warning and the real one.
- The output excerpt has to match the actual pytest output line by line. If it doesn't, the app replaces it with lines taken straight from the output.
- The requirement Pip quotes is compared with `case_requirements.json`, and the page says whether it's a direct quote or a paraphrase.
- A timeout or a pytest error is shown as a **tool problem**, not as a bug in the program.

## The page

- **Classroom example:** `calculator`, `task_counter`, or `average` (optional).
- **Request:** editable. The default is *"Investigate this program and explain the most important result to a beginner."* Try *"Suggest one next test I could write."* and the explanation changes while the evidence stays the same.
- **Run my buddy / Reset:** Reset clears the result and puts the case and request back to their defaults. Changing the case also clears the previous result, so one case's evidence never shows up under another.
- **Activity trace:** each step shows the action Pip chose, its reason, the tool result, and what happened next. Raw tool output is in a collapsible section under each step.
- **Report:** the observed evidence (case, requirement, test status, command, exit code, output excerpt) is kept separate from Pip's interpretation (finding, explanation, suggested next step, limitation).
- **Replay a saved run:** shows an earlier recorded run for when the model service is down. It is clearly marked as a replay and nothing is executed.
- **Save quota: reuse my last identical run:** off by default, so every click is a fresh live run. When ticked, the same case and request within 10 minutes shows the earlier live result instead of calling the model again, labelled *Reused result, not a new run... Nothing was executed just now*. (Changed after classmate feedback: the old box was ticked by default and a reused result looked like nothing had run.)

## Expected results

| Case | Supplied tests | What Pip should report |
|---|---|---|
| `calculator` | 1 failed, 6 passed | `divide(7, 2)` returns 3 instead of 3.5, because `divide` uses integer division (`//`). |
| `task_counter` | 3 passed | The supplied checks pass. No bug is invented, and passing tests are not treated as proof the program is perfect. |
| `average` (optional) | 1 failed, 2 passed | An empty list raises `ZeroDivisionError` instead of the required `ValueError`. |

Some failures are intentional. The sample code and supplied tests are unchanged from the starter.

## Project structure

```
app.py                 Streamlit interface
agent.py               Bounded agent loop, Gemini wrapper, report checking, replay saving
system_prompt.txt      Pip's instructions, tools, evidence rules and output format
tools.py               inspect_case and run_checks (supplied)
case_requirements.json Written requirements for each case (supplied)
sample_code/           Classroom programs (supplied, unchanged)
tests/                 Supplied pytest tests (unchanged)
checks/                My own checks for the agent loop and the app (no API key needed)
saved_runs/            Recorded live runs used by "Replay a saved run"
.streamlit/            Theme, plus an example secrets file
```

## Running it locally

Python 3.11 or newer.

```
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add a Gemini API key from Google AI Studio (the free tier is enough). That file is git-ignored.

```
python -m streamlit run app.py
```

Pip also runs from the command line, which I used to record the saved replays:

```
python agent.py calculator
python agent.py task_counter --save
```

## Tests

```
python -m pytest -q tests/        # supplied tests: 2 failures are expected
python -m pytest -q checks/       # my checks: all should pass
```

`checks/test_agent_loop.py` drives the agent loop with a scripted fake model. It covers a normal failing run, a passing run, a final answer before any evidence, a wrong status claim, malformed and unknown actions, a request for a different case, the loop limit, and model outages.

`checks/test_app_ui.py` drives the Streamlit page headlessly. It runs two cases in a row (including that a passing run shows exit code 0), then checks Reset, a forced outage, a missing key, replay labelling, and that result reuse is off by default and clearly labelled when switched on.

## Model and deployment

- Model: `gemini-3.5-flash` through the Gemini Developer API free tier (`google-genai` SDK). No paid billing. The saved replays and the report's check records were recorded with `gemini-2.5-flash`; Google stopped serving that model to newly created API keys, so the redeployed app sets `GEMINI_MODEL = "gemini-3.5-flash"` in Secrets (no code change).
- Hosting: Streamlit Community Cloud, public app.
- The API key lives only in the app's Secrets settings and is read on the server with `st.secrets`. Visitors never need a key.
- To test the outage behavior, add `FORCE_MODEL_OUTAGE = "true"` to the secrets. The app then shows an error and points to the saved replay instead of pretending a run happened.

## Limitations

- Pip only knows what the supplied tests and written requirements show. Passing tests cover the inputs they check, nothing more.
- Pip only works on the bundled classroom examples. It never runs code typed into the page.
- Free hosting sleeps after a period of no traffic, and the free model tier has rate limits. When the quota runs out, the app says so and offers a saved replay.
- The developer still decides what the requirements mean, which changes are acceptable, and whether the evidence is strong enough. Pip only advises.
