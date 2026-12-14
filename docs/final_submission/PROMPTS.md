# Prompts for completing the FX forecasting project

Read [PROJECT_BRIEF.md](PROJECT_BRIEF.md) first. Give each Codex session access to the repo and attach the original course guidelines when available. Capture the output of each prompt in the shared handoff and pass it to the next session. Each implementation session should own its own branch or checkout. One person integrates the resulting commits.

| Order | When | Owner | Model and effort | Completion evidence |
| --- | --- | --- | --- | --- |
| 1. Integrate agreed work | Start now | Integration owner | GPT-6.2 Sol · Medium | Verified merge, smoke run, assigned gaps |
| 2. Reproduce the studies | Start core and Fed now and start Nicole's lane when her snapshot is available | Workstream owners | GPT-6.2 Sol · Medium | Exact run instructions, artifacts, and limitations |
| 3. Decide what the report can claim | Prepare for Dec 14–18 meeting | Research lead and group | GPT-6.2 Astra · High | Agreed claim register and minimum remaining runs |
| 4. Clean the repo and verify the package | Start environment fixes now and complete after claim selection | Integration owner and independent verifier | GPT-6.2 Sol · Medium | Clean-checkout reproduction of every selected artifact |
| 5. Produce report and video | Once the claim register is fixed | Report lead and all presenters | GPT-6.2 Sol · Medium | Rendered PDF and recorded MP4 |
| 6. Audit the submission | Target Jan 6–8 | Teammate who did not assemble it | GPT-6.2 Astra · High | Release audit and group sign-off |

Reuse the checked handoffs and run logs for Prompts 3 and 6. Reserve additional Astra sessions for an actual split, leakage, conflicting result, or integration issue. A working core reproduction can proceed while owners finish other studies.

## 1. Bring the existing work together

```text
Read docs/final_submission/PROJECT_BRIEF.md, AGENTS.md, and the current
Git state. Work on codex/final-integration or a dedicated branch based
on it. Verify the local and remote tips and inspect the incoming diff.
Integrate Nicole's verified commit b4875cf if it is absent. Inspect any
newer work and integrate additional commits only where the group has
assigned them to this submission. Preserve Nicole's notebook and the
current paths during integration. Keep incoming work and environment
fixes in separate commits if you commit changes.

Run existing tests or smoke runs that the available inputs support.
Return the exact resulting revision, changes integrated, tests actually
run, and remaining gaps with owners and next actions. Explicitly label
checks blocked by dependencies or data. Do not push to main or upload.
```

## 2. Run the owner handoffs in parallel

Each owner runs the following prompt with their lane appended. A smoke run exercises the pipeline. A cached rebuild verifies downstream analysis and rendering. A clean reproduction runs the experiment from its stated inputs and reproduces the report evidence. Record which one was completed.

```text
Read docs/final_submission/PROJECT_BRIEF.md and reproduce my assigned
workstream. Start from its agreed code revision and a clean environment.
Record the Python and package versions actually tested, exact commands,
configs, seeds, input snapshots and hashes, the source and permission
status of each external input, target and split definitions, model and
metric settings, and runtime/hardware. Map each proposed report table or
figure to its generating code and output path.

Return the run result and any differences from the saved result. Show
what you regenerated from a full fit, what you verified from cached
predictions, and what remains missing. Give the earliest failing step
and its owner for anything blocked. Preserve original evidence and keep
methodology changes in a separate commit.
```

**Core and depth owner**

```text
Use the checked-in core and deeper runbooks. Regenerate the headline
table from saved predictions first, then reproduce each run required
for the agreed evidence from the pinned input snapshot. Verify forecast
keys, target values, credit-on/off support, target maturity, and the
equal-currency aggregation. Keep the historical depth follow-up distinct
from an independent holdout. Record every completed horizon/credit case.
```

**Nicole or the clustering owner**

```text
Run notebooks/3mo_fx_results.ipynb in a fresh kernel, top to bottom.
Trace imports and setup, including FX_ROOT, and pin the exact BIS,
market, macro, and geopolitical data snapshots used. Record how and
when fixed cluster memberships and first-window RFECV features were
chosen and reused, and when model configurations were selected.

Identify the exact cells behind the three-month random-walk table.
Export one row per window, model, currency, forecast origin, and
horizon with split/window metadata, the realized target, prediction,
and baseline predictions where available. Preserve window IDs when
forecast origins repeat. Regenerate the displayed metric from the
export, including the mean across currency-level window medians.
```

**Fed and politics owner**

```text
Follow docs/us_politics/README.md. Run the checks and the configurations
that support the claims proposed for the report. Reconcile the current
Fed stance and interactions evidence with the older client summary.
Export the exact periods, reference model, scores, and robustness
outputs. Explain which periods influenced choices and reproduce the
negative or weak results that affected the team's decisions.
```

## 3. Decide what can be compared

```text
Read the original course guidelines, PROJECT_BRIEF.md, the latest owner
handoffs, and the results they identify. Create a claim register with
claim, owner, code revision, generating command, evidence file,
sample and metric, reproduction status, and report destination.

Test proposed cross-study comparisons for matching origin and horizon,
currency and target, sign and units, availability rules, evaluation
dates, forecast benchmark, and aggregation. Check cluster provenance,
fit-only preprocessing, tuning chronology, and repeated rolling-window
origins. Classify each comparison as directly supported, possible with
a common-support rescore, requiring a refit, or a separate study. For a
rescore, specify the duplicate-origin policy and how the sample changes.

Use the core backtest as the proposed anchor. Explain how Nicole's
rolling-window R-squared and the Fed reference-model comparisons can
contribute without flattening them into the core RMSE comparison.
Recommend only runs that would materially affect an agreed claim.
Return the report outline, missing evidence and owners, and decisions
for the Dec 14–18 meeting. Do not change code or launch training.
```

## 4. Clean up the agreed submission workflows

```text
Apply the agreed claim register on the integration branch. Keep the
current package layout and entry points where practical. Make the root
README the starting point for installation, data access, smoke checks,
full reproduction, output interpretation, and adding another model.
Pin versions from clean, tested environments. If one Python version
cannot cover all submitted workflows, document and test each required
environment and make installation paths unambiguous.

Apply the Recommended code structure in PROJECT_BRIEF.md. Start with a
short inventory of entry points and proposed extractions. Reuse existing
package modules for loading, features, fitting, and evaluation where
the underlying behavior agrees. Keep each study's chronological split,
baselines, and score aggregation explicit. Use classes for shared
stateful fit/predict behavior and functions for scores and deterministic
transforms. Configure experiment settings and document changed public
interfaces and file responsibilities.

For any notebook extraction, reproduce the original run first. Preserve
the current entry point where practical. Check predictions, keys, actuals,
and scores after each move. Regenerate or version affected bundles
through the existing runners when a source hash or path changes.
Keep research protocol changes in separate commits. Give each report
figure, table, or numerical result a generating command, output path,
and expected check. Preserve agreed evidence before cleaning temporary
files or stale paths.

Use a fresh checkout to run each submission workflow and verify the
outputs. Log the exact commands, tests, outputs and any differences.
If a required result cannot be regenerated with the submitted inputs
and code, return it to the claim owner for a fix or a wording/scope
decision before the report freezes.
```

## 5. Build the report, walkthrough, and conditional poster

```text
Use the course guidelines, docs/reports/REPORT_PREFERENCES.md, the frozen
claim register, and the verified source package. Draft the final PDF
starting with Background then Introduction. Include definitions,
assumptions, prior work and ownership, data and actual model dimensions,
architectures, splits, results, failed attempts, limitations, future
work, and individual reflections supplied by the team. Keep sample
counts and metrics specific to each study. Trace every quantitative
statement, figure, and table to its generating command and artifact.
Render and inspect every page.

Create an approximately 15-minute walkthrough with a segment for each
member. Show the objective, repo layout, environment setup, a real
smoke run, location and interpretation of results, and next steps.
Include pointers to the full experiments where runtime precludes showing
them live. Give each presenter the exact screen, command, and output
they will demonstrate. Leave personal reflections and contributions
for the people who did the work to supply. If the group confirms a
poster, prepare it from the same evidence and verify sharing permissions.
```

## 6. Verify what the group will submit

```text
Act as the next student group receiving this package. Use the README
from a clean checkout with only the documented access and environments.
Check the full reproduction logs and independently regenerate the
headline results and any high-risk artifacts. Verify that all PDF
claims, figures and tables have corresponding source, commands, and
results. Check report readability, MP4 playback and duration, each
member's segment, dependency pins, notebooks, and the data permissions.

Check the package against the course requirements, including the final
PDF, complete documented source, README, requirements.txt, permitted
supporting files, notebooks where applicable, MP4, and the poster only
if required. Check for credentials, machine-specific dependencies, and
unsupported claims. Confirm each owner has reviewed the AI-assisted
work and can explain their code and methodology. Return pass/fail
evidence and concrete fixes. Prepare the package for the group's single
Drive upload by Jan 9, 2027 at noon ET. Do not upload without direction.
```
