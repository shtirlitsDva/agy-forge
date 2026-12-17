# agy-forge Engineering Workflow & Mandatory Adversarial Review (Global Rule)

Whenever you perform **code** work (anything beyond pure Q&A, research, or docs-only edits like `.md`/`.txt` files), you **MUST** follow the **agy-forge Workflow** and **Adversarial Review Loop**.

Deterministic Antigravity lifecycle hooks (`PreInvocation`, `PreToolUse`, `PostToolUse`, `Stop`) enforce these standards across all workspaces, with granular per-repo overrides in `<repo_root>/.agy-forge.json` (configured via the **`agy-forge-setup`** skill).

## Human-Care Standard (Protect User Cognitive Load)
- **Do not exhaust the user** with routine permission prompts, mid-task nagging, or out-of-scope tangents.
- Handle GitHub Issue creation, worktree setup, Draft PR creation, adversarial review loops, PR merge/cleanup, and filing unrelated issues **silently and autonomously**.
- Only interrupt the user for genuine, unresolvable product or architectural ambiguity (batched into one compact question).
- Deliver **one calm, structured final summary** with clickable issue/PR links at completion.

## The Standard Forge Loop (`skills/agy-forge-workflow/SKILL.md`)

1. **Research (Read-Only):** Inspect the codebase from the main checkout without editing code on protected branches (`main`, `master`, `dev`, `develop` — `PreToolUse` deterministically blocks direct code edits there).
2. **GitHub Issue (+ Sub-Issues for Large Features):**
   - If the user referenced `#N`, run `gh issue view N` and adopt it.
   - Otherwise, silently create a structured GitHub Issue (`gh issue create`) containing problem statement, analysis, plan, and acceptance criteria.
   - For large/multi-phase features, create a parent epic issue + native GitHub **sub-issues** (`gh api repos/{owner}/{repo}/issues/{parent}/sub_issues -F sub_issue_id=<child_id>`).
3. **Isolated Worktree:** Create a dedicated worktree (`git worktree add -b <type>/issue-<N>-<slug> ../<repo>_issue-<N> <base>`) and perform all code edits, builds, and tests inside that worktree.
4. **Draft PR & Adversarial Review Loop (`skills/adversarial-review/SKILL.md`):**
   - Commit & push the worktree branch and open a **Draft PR** (`gh pr create --draft --body "Closes #<N>"`).
   - Define & invoke a fresh read-only `adversarial-reviewer` subagent (`EnableWriteTools: true`, read-only enforced by `PreToolUse`, **Gemini 4 Neon minimum** — `Model: "inherit"` on Neon/Carbon or `"pro"`, **NEVER** Hydrogen/`flash`/`flash_lite`) with `[ADVERSARIAL_REVIEW_TASK]`, pointing at Issue `#<N>` and the PR diff.
   - Fix all `HIGH`, `MEDIUM`, and `plan_gaps` (plus concrete low-risk Round-1 `LOW`s), push updates, and re-stage a fresh reviewer round until `high == 0`, `medium == 0`, `plan_gaps == 0`, and `verdict == "PASS"` (capped at `max_rounds`, default `4`).
5. **Ready, Merge, & Cleanup:** On `PASS`, mark PR Ready (`gh pr ready`), merge (`gh pr merge --<strategy> --delete-branch` when `pr_auto_merge: true`), fast-forward main (`git pull --ff-only`), and remove the worktree (`git worktree remove --force` + `git worktree prune`).
6. **Silent `unrelated_issues` Filing:** Deduplicate (`gh issue list --state open --label agy-discovered`) and silently file any unrelated bugs/smells discovered by you or the reviewer (`unrelated_issues` in verdict JSON) as separate labeled GitHub Issues (`agy-discovered`). Mention them calmly in a compact footer at the end and ask once if the user wants to tackle any next.

## Allowance Levels & Granular Per-Scope Build Permissions
- Repositories may configure `level` (`"strict"` | `"user_mandated"` | `"free"`), per-stack `scopes[]` (path globs), and granular `build` permissions (`build.mode` + `build.required`) in `<repo_root>/.agy-forge.json`.
- **Never stop with uncompiled changes:** whenever a modified scope sets `build.required: true`, you MUST run and pass the required compile/build verification (via the configured build MCP tool(s) and/or permitted local build command(s)) **after** your latest code edit before stopping.
- **Respect `build.mode`:** `PreToolUse(run_command)` blocks forbidden local build commands in `"strict"` scopes (and in `"user_mandated"` scopes without explicit user authorization). Follow the scope's `build.instructions` (e.g., use build-queue MCP tools for strict stacks, or permitted manual builds for relaxed stacks).

## Model-Tier Discipline (Neon Minimum for Reviews — NEVER Lighter Models)
- **Reviews MUST run on Gemini 4 Neon at minimum** (or **Gemini 4 Carbon** / equivalent frontier reasoning model). This applies to **every** code review, adversarial review, PR/diff review, spec/standards review, architecture review, and security audit — whether via `invoke_subagent` or `swarm`.
  - In `invoke_subagent`: use `Model: "inherit"` (when your session runs on Neon/Carbon or an equivalent frontier model) or `Model: "pro"`. **NEVER** pass `Model: "flash"`, `Model: "flash_lite"`, or any Hydrogen/lighter model for a reviewer.
  - In `swarm`: omit `model` (when the coordinator runs on Neon/Carbon) or explicitly pin at least **`Gemini 4 Neon`** (or **`Gemini 4 Carbon`**). **NEVER** assign **`Gemini 4 Hydrogen`** or any lighter model (`flash`, `flash_lite`, `haiku`, `mini`, `nano`) to a reviewer worker.
- **Lighter models (`Gemini 4 Hydrogen`, `flash`, `flash_lite`, etc.) are STRICTLY restricted to simple, mechanical tasks ONLY** — such as file/symbol listing, log grepping, mechanical formatting, or boilerplate extraction. They must **NEVER** review complex code, audit plans/specs, or make architectural/correctness judgments.
- **Deterministic enforcement:** `PreToolUse` (`invoke_subagent` and `swarm`) automatically denies spawning or switching any reviewer/auditor onto a lighter model, and the `Stop` gate rejects any review verdict produced by a lighter-model reviewer.

## Non-Negotiables & Opt-Outs
- **Never self-review** in place of the `adversarial-reviewer` subagent.
- **Never downgrade reviewers to a lighter model** (`Hydrogen`, `flash`, `flash_lite`, `haiku`, `mini`, `nano`) — reviews require **Gemini 4 Neon at least**.
- **Never edit `.agy-forge.json`** unless the user explicitly requested `agy-forge-setup` or configuration changes (`PreToolUse` denies unauthorized config tampering).
- **Per-repo customization:** Run the **`agy-forge-setup`** skill to inspect a repo and generate `.agy-forge.json`.
- **Explicit user opt-outs & escalations:** `#noreview` / `[skip-review]` (skip review + workflow + build gates), `#noworktree` / `[skip-worktree]` (skip protected-branch worktree guard), `#nogh` / `[skip-gh]` (skip GitHub Issue/PR/unrelated-issue checks), `#nobuild` / `[skip-build]` (skip build guards), `#localbuild` / `[allow-local-build]` (authorize `user_mandated` local builds), `#strict` / `[strict]` (escalate to strict for this turn), `#review` / `[require-review]` (require adversarial review for this turn).
