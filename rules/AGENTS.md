# Mandatory Adversarial Review Loop (Global Rule)

Whenever you finish implementing, fixing, or refactoring **code** (anything other than pure Q&A, research, or docs-only edits like `.md`/`.txt` files), you **MUST** run the **Adversarial Review Loop** before presenting your work as complete.

A deterministic `Stop` lifecycle hook (`adversarial-review`) enforces this rule across all workspaces. It will **block you from stopping** if non-doc code changed without a verified passing verdict from a fresh adversarial reviewer subagent.

## The Loop

1. **Finish coding & local verification** (build/tests/typecheck).
2. **Read the `adversarial-review` skill** (`skills/adversarial-review/SKILL.md`) for the exact reviewer system prompt and verdict schema.
3. **Define & invoke a fresh adversarial subagent:**
   - Call `define_subagent` with `Name: "adversarial-reviewer"`, `EnableWriteTools: true` (so it can run `git diff`, `git log`, and tests; the plugin's `PreToolUse` hook deterministically blocks it from writing or editing files), using the system prompt from the `adversarial-review` skill.
   - Call `invoke_subagent` with `TypeName: "adversarial-reviewer"`, `Role: "Adversarial Reviewer (Round N)"`, and a prompt starting with `[ADVERSARIAL_REVIEW_TASK]` that provides:
     - The exact plan/spec source(s) (plan artifact path, spec/PRD path, and/or verbatim user requirements & phases)
     - The changed code files and diff command (e.g., `git diff` / `git status`)
     - The round number (`Round 1` = full adversarial audit; `Round 2+` = fix verification + regression check with LOW freeze & no goalpost-moving)
     - Any prior round findings and how they were fixed (for `Round 2+`)
   - End your turn to wait for the subagent's message (do not poll; the `Stop` hook allows pausing while `fullyIdle` is `false`).
4. **Act on findings (strict, calibrated severity policy):**
   - **HIGH & MEDIUM & Plan Gaps (`plan_gaps > 0`):** **MUST ALL BE FIXED.** Never rationalize away a valid HIGH, MEDIUM, or missing/partial plan phase.
   - **LOW (common-sense rule):**
     - **Round 1:** Fix every concrete, low-risk LOW (dead code, unused variable, misleading name, missing trivial guard). For purely stylistic, speculative, or contrived multi-precondition LOWs, decline them with a 1-line rationale instead of churning the codebase.
     - **Round 2+:** Reviewer freezes new stylistic/speculative LOWs on unchanged code, does not move goalposts with exotic re-audits, and only verifies fixes + checks for real regressions so loops converge reliably.
5. **Re-stage until clean:**
   - If you edited ANY code file to fix findings, spawn a **fresh** `adversarial-reviewer` subagent (`Round N+1`) on the updated code.
   - Repeat until the reviewer's structured ```adversarial-review-verdict``` block reports:
     - `high == 0`
     - `medium == 0`
     - `plan_gaps == 0`
     - `verdict == "PASS"`
   - Hard cap: `max_rounds` (configured in the plugin's `settings.json`, default `4`). If blockers still remain at the cap, stop and escalate the unresolved findings transparently to the user.

## Non-Negotiables

- **Never self-review in place of the subagent.** The hook only accepts verdicts arriving from a verified `adversarial-reviewer` subagent `SYSTEM_MESSAGE` spawned *after* the last code edit.
- **Never soften the reviewer's brief.** Pass the full adversarial rubric and let the reviewer read the plan files and code directly.
- **Opt-out:** Only skip if the user explicitly includes `#noreview` or `[skip-review]` in their prompt, or if only documentation files changed.
