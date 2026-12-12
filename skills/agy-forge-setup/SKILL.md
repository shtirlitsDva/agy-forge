---
name: agy-forge-setup
description: >-
  Interactive, low-cognitive-load repository configuration wizard for agy-forge.
  Inspects the repository's git remotes, branches, GitHub CLI auth, merge settings,
  and labels, then creates or updates `.agy-forge.json` with granular per-repo
  workflow & review settings and ensures the `agy-discovered` label exists.
  Use when the user asks to configure, set up, customize, or relax/tighten agy-forge
  for a repository.
---

# agy-forge Repository Setup Wizard

Use this skill to configure granular per-repo settings in `<repo_root>/.agy-forge.json`
with **minimal user friction** (at most one concise `ask_question` call).

---

## Step 1: Inspect Repository Context (Read-Only)

Run a single quick read-only inspection in the main repository root:
1. Main repo root & existing `.agy-forge.json` (or `.gemini/agy-forge.json`) if present.
2. Git remotes (`git remote -v`) — detect whether `origin` (or another remote) points to `github.com`.
3. Active & default branches (`git branch -a`, `git symbolic-ref refs/remotes/origin/HEAD`).
4. If GitHub remote exists, inspect via `gh`:
   - `gh auth status`
   - `gh repo view --json defaultBranchRef,rebaseMergeAllowed,squashMergeAllowed,mergeCommitAllowed,viewerPermission`
   - `gh label list --search agy-discovered`

## Step 2: Recommend & Confirm in ONE Compact Question

Do **not** ask 10 separate questions. Based on Step 1's findings, present a single
`ask_question` call (2–3 crisp multiple-choice questions max):

1. **Workflow preset:**
   - `(Recommended) Strict Forge (GitHub)` — worktrees required, GH Issue + Draft PR + auto-merge + sub-issues + silent `agy-discovered` filing + adversarial review gate.
   - `Team PR Review (no auto-merge)` — same strict Forge workflow, but marks PR Ready and waits for human/CI merge (`pr_auto_merge: false`).
   - `Local / Non-GitHub` — worktrees + adversarial review gate only (`require_github_issue: false`, `require_github_pr: false`, `file_unrelated_issues: false`).
   - `Review Gate Only` — adversarial review Stop gate only (`require_worktree: false`, GitHub gates disabled).
2. **Merge strategy & base branch** (only if GitHub repo):
   - Auto-detected recommended strategy from `gh repo view` (`rebase` / `squash` / `merge`) and base branch (`auto` / `dev` / `main` / `master`).
3. **Track `.agy-forge.json` in git or keep local?**
   - `(Recommended) Commit .agy-forge.json` (shared team config) vs `Add .agy-forge.json to .git/info/exclude` (personal local config).

## Step 3: Apply Configuration

1. Write `<repo_root>/.agy-forge.json` (only include settings relevant to the repo; omitted keys inherit strict defaults from plugin `settings.json`).
   > **Note:** `PreToolUse` automatically permits writing `.agy-forge.json` when the user requested `agy-forge-setup` / `agy-forge` configuration.
2. If this is a GitHub repo and `workflow.file_unrelated_issues` is `true`, ensure the label exists:
   ```bash
   gh label create "<unrelated_issue_label>" --color "FBCA04" --description "Unrelated issue discovered by an Antigravity agent during work or review" --force
   ```
3. If the user chose local-only tracking, append `.agy-forge.json` to `.git/info/exclude` (avoiding dirtying `.gitignore`).

### Full `.agy-forge.json` Schema Reference

```json
{
  "enabled": true,
  "max_rounds": 4,
  "reviewer_model": "inherit",
  "fail_on_plan_gaps": true,
  "workflow": {
    "require_worktree": true,
    "protected_branches": ["main", "master", "dev", "develop"],
    "base_branch": "auto",
    "worktree_root": "../",
    "require_github_issue": true,
    "require_github_pr": true,
    "pr_draft_during_review": true,
    "pr_auto_merge": true,
    "pr_merge_strategy": "rebase",
    "pr_review_comments": true,
    "use_sub_issues": true,
    "file_unrelated_issues": true,
    "unrelated_issue_label": "agy-discovered",
    "github_remote": "origin",
    "allow_no_github_fallback": true
  }
}
```

## Step 4: Confirm Cleanly

Report the written `.agy-forge.json` path, active effective rules in a compact 4-line summary, and whether the `agy-discovered` label is ready.
