---
name: agy-forge-workflow
description: >-
  End-to-end, human-cognitive-load-protecting engineering workflow for agy-forge:
  read-only research -> GitHub Issue (with native sub-issues for large features) ->
  isolated git worktree -> implement & test -> Draft PR -> adversarial review loop ->
  mark Ready & auto-merge -> worktree cleanup -> silent deduplicated unrelated-issue
  filing -> one calm final summary. Load automatically before starting any code change.
---

# agy-forge Engineering Workflow (Human-Care Standard)

> **Core Principle — Protect the Human Mind:**
> Human attention is finite and fragile. Do **not** exhaust the user with routine
> permission prompts, mid-task chatter, or out-of-scope tangents. Handle routine
> engineering hygiene silently (issues, worktrees, draft PRs, review loops, cleanup,
> filing unrelated bugs) and present **one calm, clear summary** when finished.
> Only interrupt the user when there is a genuine, unresolvable product or
> architectural ambiguity — and batch any necessary questions into **one** compact call.

---

## Configuration Check

Effective settings are loaded by deep-merging plugin `settings.json` with optional
`<main_repo>/.agy-forge.json` (or `.gemini/agy-forge.json`). Defaults are **strict**:
- `workflow.require_worktree: true` (enforced by `PreToolUse` on protected branches)
- `workflow.require_github_issue: true` (enforced by `Stop` on GitHub repos)
- `workflow.require_github_pr: true` (enforced by `Stop` on GitHub repos)
- `workflow.pr_draft_during_review: true`
- `workflow.pr_auto_merge: true` (`pr_merge_strategy: "rebase"`)
- `workflow.use_sub_issues: true`
- `workflow.file_unrelated_issues: true` (`unrelated_issue_label: "agy-discovered"`)
- `enforce_reviewer_model_tier: true` (**Gemini 4 Neon minimum** for all reviews; `PreToolUse` + `Stop` deterministically reject Hydrogen/`flash`/`flash_lite`/lighter-model reviewers; lighter models are for mechanical tasks only)

If a repository needs custom settings (e.g., disable auto-merge, custom base branch,
or disable GitHub enforcement), run the **`agy-forge-setup`** skill.

---

## The 7-Phase Forge Lifecycle

### Phase 0: Read-Only Research & Analysis
1. Stay read-only in the main checkout (`cwd` on `main`/`master`/`dev`). Do **not**
   edit code files on protected branches (`PreToolUse` will deterministically deny it).
2. Inspect relevant code, tests, and repo conventions.
3. If you notice any **unrelated bug or code smell** outside the user's task, jot it
   down silently in your working notes — do **not** derail the current task or
   interrupt the user.

### Phase 1: GitHub Issue (and Sub-Issues for Large Features)
When ready to implement (and `workflow.require_github_issue` is true on a GitHub repo):
1. **If the user already referenced an issue (`#42` or issue URL):**
   - Run `gh issue view 42` to read full context and adopt it. Do **not** create a duplicate.
2. **Otherwise, silently create the GitHub Issue** (do not ask permission):
   ```bash
   gh issue create \
     --title "<type>: <concise summary>" \
     --body "<Problem/Goal, Codebase Analysis, Implementation Plan, Acceptance Criteria>"
   ```
   This issue becomes the authoritative **Plan Source** for the `adversarial-reviewer`.
3. **For large / multi-phase features (`workflow.use_sub_issues: true`):**
   - Create one **parent epic issue** (`#P`) containing the high-level architecture
     and vertical-slice breakdown.
   - Create focused **sub-issues** (`#S1`, `#S2`, ...) for each vertical slice and
     attach each child to the parent using GitHub's native sub-issues REST API:
     ```bash
     # 1. Create child issue and fetch its numeric database ID
     CHILD_URL=$(gh issue create --title "<slice title>" --body "<slice plan & acceptance criteria>")
     CHILD_NUM=$(basename "$CHILD_URL")
     CHILD_ID=$(gh api "repos/{owner}/{repo}/issues/${CHILD_NUM}" --jq '.id')

     # 2. Link child as a native sub-issue of parent #P
     gh api "repos/{owner}/{repo}/issues/${PARENT_NUM}/sub_issues" -F "sub_issue_id=${CHILD_ID}"
     ```
   - Implement each sub-issue cleanly in its own worktree/PR (`Closes #<S>`) or
     reference the parent & sub-issues cleanly.

### Phase 2: Isolated Git Worktree
1. Always create a dedicated worktree off the latest base branch (`main`/`master`/`dev`):
   ```bash
   git worktree add -b <type>/issue-<N>-<slug> ../<repo>_issue-<N> <base>
   ```
2. Perform **all** code edits, builds, and tests inside that worktree directory
   (using absolute paths inside `../<repo>_issue-<N>`). Never leave edits in the
   shared main checkout.

### Phase 3: Implement & Locally Verify
1. Implement the full plan and write/update tests inside the worktree.
2. Run build, linter, and test suite locally until green.
3. Keep tracking any unrelated issues you spot silently (still do not interrupt the user).

### Phase 4: Draft PR + Adversarial Review Loop
1. Commit your verified changes in the worktree and push the feature branch:
   ```bash
   git -C ../<repo>_issue-<N> add -A
   git -C ../<repo>_issue-<N> commit -m "<type>: <summary> (#<N>)"
   git -C ../<repo>_issue-<N> push -u origin HEAD
   ```
2. Open a **Draft PR** linked to the issue (`Closes #<N>`):
   ```bash
   gh pr create --draft --base <base> \
     --title "<type>: <summary>" \
     --body "Closes #<N>\n\n## Summary\n..."
   ```
3. Run the **`adversarial-review`** skill (`skills/adversarial-review/SKILL.md`):
   - **Model-tier requirement (Neon minimum):** Invoke the fresh `adversarial-reviewer` with `Model: "inherit"` (on Neon/Carbon/frontier) or `Model: "pro"` — **NEVER** `flash`, `flash_lite`, `Hydrogen`, or any lighter model (lighter models are strictly for mechanical tasks only; `PreToolUse` blocks lighter-model reviewers and `Stop` rejects their verdicts).
   - Point the fresh `adversarial-reviewer` subagent at:
     - **Plan Source:** Issue `#<N>` (and any parent epic/plan artifact)
     - **Diff:** `gh pr diff <P>` (or `git -C ../<repo>_issue-<N> diff <base>...HEAD`)
   - If `FAIL`: fix every `HIGH`, `MEDIUM`, and `plan_gaps` (plus sensible Round-1 `LOW`s) in the worktree, re-run tests, commit & push to the Draft PR, and spawn a fresh reviewer round until `PASS`.
   - When `workflow.pr_review_comments: true`, optionally post a compact review summary comment on the PR (`gh pr comment <P> --body "..."`) recording rounds and final `PASS`.

### Phase 5: Mark Ready, Auto-Merge, & Cleanup
Once `adversarial-reviewer` returns **`PASS`** (`high == 0, medium == 0, plan_gaps == 0`):
1. Mark the PR Ready for Review:
   ```bash
   gh pr ready <P>
   ```
2. If `workflow.pr_auto_merge: true`, merge cleanly using `workflow.pr_merge_strategy` (default `rebase`):
   ```bash
   gh pr merge <P> --rebase --delete-branch
   ```
   *(If branch protection or required CI checks block immediate merge, leave the PR Ready and report the PR link cleanly in your final summary.)*
3. Sync the main checkout and clean up all temporary worktree leftovers automatically:
   ```bash
   git pull --ff-only origin <base>
   git worktree remove --force ../<repo>_issue-<N>
   git worktree prune
   ```

### Phase 6: Silently Deduplicate & File `unrelated_issues`
Collect all unrelated issues found during Phase 0–3 (by you) and Phase 4 (from the reviewer's `unrelated_issues` verdict field):
1. Check existing open issues first to avoid duplicates:
   ```bash
   gh issue list --state open --label agy-discovered --limit 50
   ```
2. Ensure the label exists (one-time per repo, idempotent):
   ```bash
   gh label create agy-discovered --color FBCA04 --description "Unrelated issue discovered by an Antigravity agent" --force
   ```
3. For each genuinely new unrelated issue, silently file a crisp, standalone GitHub Issue:
   ```bash
   gh issue create --label agy-discovered \
     --title "<concise issue title>" \
     --body "Discovered during #<N> / PR #<P> (kept out of scope).\n\n- **Location:** \`file:line\`\n- **Severity:** <severity>\n- **Details:** <evidence & why it matters>"
   ```

### Phase 7: One Calm Final Summary
Present a single, concise final message to the user:
1. **What shipped:** 2–4 bullets + clickable links to Issue `#<N>` and merged (or ready) PR `#<P>` + review rounds count.
2. **Filed unrelated issues (if any):** a compact table (`Issue | Severity | Summary`) followed by one gentle, low-pressure question:
   > *"I filed these unrelated issues separately so they didn't clutter this PR. Want me to look into any of them next (e.g. `#42, #43`), or leave them for later?"*

---

## Opt-Out Tokens (User-Explicit Only)
- `#noreview` / `[skip-review]`: skips both the adversarial review gate and workflow gates.
- `#noworktree` / `[skip-worktree]`: skips the `PreToolUse` protected-branch worktree guard.
- `#nogh` / `[skip-gh]`: skips GitHub Issue/PR/unrelated-issue `Stop` checks (adversarial review still runs).
