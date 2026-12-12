# agy-forge

A global plugin for **Google Antigravity** (CLI, App, and IDE) that enforces a **human-cognitive-load-protecting engineering workflow** and a **deterministic, zero-sycophancy adversarial code & plan-adherence review loop** — complete with isolated worktrees, GitHub Issues & native sub-issues, Draft PR reviews, automatic cleanup, silent `unrelated_issues` filing, and granular per-repo configuration.

## Why?

1. **Prompt rules alone are probabilistic:** After 25+ tool calls, an agent can forget to create a worktree, skip plan phases, or rubber-stamp its own work.
2. **Human attention is fragile:** Constantly interrupting the user with routine questions ("should I open an issue?", "should I file this unrelated bug?", "want me to merge?") causes prompt fatigue.

`agy-forge` pairs concise global rules and workflow skills with **Antigravity lifecycle hooks** (`PreInvocation`, `PreToolUse`, `PostToolUse`, `Stop`) so agents handle routine engineering hygiene deterministically and silently, interrupting the user only for real decisions and presenting **one calm summary** at completion.

## The Forge Workflow

```mermaid
flowchart LR
    A["User Prompt"] --> B["Read-Only Research"]
    B --> C["Silent GH Issue\n(+ Sub-Issues if large)"]
    C --> D["Isolated Git Worktree\n(PreToolUse enforced)"]
    D --> E["Implement & Test"]
    E --> F["Push & Open Draft PR"]
    F --> G["Fresh Adversarial Reviewer\n(Read-Only Subagent)"]
    G -->|FAIL| E
    G -->|PASS| H["Mark Ready & Merge PR\n+ Cleanup Worktree"]
    H --> I["Silently Deduplicate &\nFile unrelated_issues"]
    I --> J["One Calm Final Summary\nto User"]
```

## What It Enforces

- **Protected-branch worktree guard (`PreToolUse`):** Deterministically denies non-doc code edits directly on protected branches (`main`, `master`, `dev`, `develop`) in the main checkout (`workflow.require_worktree: true`), steering agents into isolated linked worktrees while allowing docs-only edits, unborn HEAD repos, and feature branches.
- **Deterministic adversarial review `Stop` gate:** Blocks turn completion whenever non-doc code changed without a transcript-verified `PASS` verdict (`high == 0`, `medium == 0`, `plan_gaps == 0`) from a fresh read-only `adversarial-reviewer` subagent spawned *after* the last code edit.
- **Deterministic GitHub workflow `Stop` gate (strict default on GitHub repos):**
  - Verifies a real GitHub Issue on the repo's `owner/repo` (`gh issue create` or `gh issue view` for an existing `#N`).
  - Supports native **GitHub sub-issues** for large/multi-phase features (`workflow.use_sub_issues: true`).
  - Verifies a real GitHub PR on the repo's `owner/repo` (`gh pr create` / `view` / `merge`) and ensures Draft PRs are finalized (`gh pr ready` / `gh pr merge`) when `pr_auto_merge: true`.
  - Parses `unrelated_issues` from the reviewer's verdict JSON (never blocking `PASS`) and verifies they are deduplicated and filed as labeled GitHub Issues (`agy-discovered`) before stopping.
- **Calibrated two-axis adversarial audit (`skills/adversarial-review/SKILL.md`):**
  1. **Plan & Spec Adherence Matrix:** Grades every phase, deliverable, and acceptance criterion (`IMPLEMENTED`, `PARTIAL`, `MISSING`, `STUBBED / FAKE`). Any missing/incomplete/stubbed item is automatically `HIGH`.
  2. **Programming Correctness & Architecture:** Checks logic bugs, realistic edge cases, regressions, and weak tests — grounded in realistic impact and threat model with Round 2+ convergence discipline (LOW freeze & no goalpost-moving).
- **Read-only reviewer & anti-tamper boundaries (`PreToolUse`):** Denies `write_file`/`edit_file` inside `adversarial-reviewer`, blocks tampering with `.state/` files, and blocks unauthorized edits to `.agy-forge.json` outside explicit setup requests.
- **Multi-agent shared-`cwd` & worktree isolation:**
  - Concurrent agents can all start with `cwd` in the shared main checkout (`dev`/`master`) while working in their own sibling or nested worktrees (`git worktree add`).
  - Clean remote fast-forward pulls, clean multi-commit PR rebases (`git patch-id --stable`), post-PASS cleanup, and read-only / test-runner reviewers on `dev` never trigger false positives, while peer agents' concurrent worktrees are never adopted.
- **Granular per-repo config + setup wizard (`skills/agy-forge-setup/SKILL.md`):** Strict global defaults in `settings.json`, cleanly overridden per repo in `<repo_root>/.agy-forge.json` (or `.gemini/agy-forge.json`).

## Installation

### Option 1: Clone directly into Antigravity's global plugins directory

```bash
git clone https://github.com/shtirlitsDva/agy-forge.git ~/.gemini/config/plugins/agy-forge
```

### Option 2: Clone into your dev folder and symlink / junction

**Windows (PowerShell):**
```powershell
git clone https://github.com/shtirlitsDva/agy-forge.git "$env:USERPROFILE\src\agy-forge"
cmd /c mklink /J "$env:USERPROFILE\.gemini\config\plugins\agy-forge" "$env:USERPROFILE\src\agy-forge"
```

**macOS / Linux:**
```bash
git clone https://github.com/shtirlitsDva/agy-forge.git ~/src/agy-forge
ln -s ~/src/agy-forge ~/.gemini/config/plugins/agy-forge
```

Verify Antigravity discovers it:
```bash
agy plugin list
```

Expected output includes:
```text
- agy-forge (enabled, 2.0.0)
    Components: 3 skills, 1 rule, 1 hook
```

> **Note:** `hooks.json` invokes `python hooks/review_gate.py` (Python 3.10+, pure stdlib, zero third-party packages). If your system exposes `python3` instead of `python`, adjust the command in `hooks.json`.

## Per-Repo Configuration (`.agy-forge.json` & `agy-forge-setup`)

Global defaults live in `settings.json` (strict by default). To customize any repository, ask your agent to run the **`agy-forge-setup`** skill, or place `.agy-forge.json` (or `.gemini/agy-forge.json`) in the repository root:

```json
{
  "enabled": true,
  "max_rounds": 4,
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

### Configuration Reference

| Key | Default | Description |
| :--- | :--- | :--- |
| `enabled` | `true` | Master enable/disable switch (can also be overridden per repo). |
| `max_rounds` | `4` | Max review rounds / gate blocks per review cycle before escalating to the user. |
| `workflow.require_worktree` | `true` | Deny non-doc code edits on protected branches in the main checkout via `PreToolUse`. |
| `workflow.protected_branches` | `["main", "master", "dev", "develop"]` | Branches protected from direct code edits in the main checkout. |
| `workflow.base_branch` | `"auto"` | Explicit base branch (also treated as protected) or `"auto"`. |
| `workflow.worktree_root` | `"../"` | Suggested parent directory for sibling worktrees. |
| `workflow.require_github_issue` | `true` | Require verified GitHub Issue proof on GitHub repos before stopping. |
| `workflow.require_github_pr` | `true` | Require verified GitHub PR proof on GitHub repos before stopping. |
| `workflow.pr_draft_during_review` | `true` | Open PRs as Draft during the adversarial review loop. |
| `workflow.pr_auto_merge` | `true` | Require Draft PRs to be marked Ready & merged after `PASS`. |
| `workflow.pr_merge_strategy` | `"rebase"` | Merge strategy hint (`"rebase"`, `"squash"`, or `"merge"`). |
| `workflow.pr_review_comments` | `true` | Post compact review summary comment on the PR. |
| `workflow.use_sub_issues` | `true` | Break large/multi-phase features into parent epic + native GitHub sub-issues. |
| `workflow.file_unrelated_issues` | `true` | Deduplicate and file reviewer-reported `unrelated_issues` as labeled GitHub Issues before stopping. |
| `workflow.unrelated_issue_label` | `"agy-discovered"` | Label applied to auto-filed unrelated issues. |
| `workflow.github_remote` | `"origin"` | Git remote name used to detect the repo's GitHub `owner/repo` slug. |
| `workflow.allow_no_github_fallback` | `true` | Gracefully skip GitHub checks on non-GitHub / local repos (`false` fails closed). |
| `doc_extensions` / `doc_basenames` / `code_file_patterns` | See `settings.json` | Exclude pure docs while gating build/dependency `.txt` files (`CMakeLists.txt`, `requirements*.txt`, etc.). |
| `skip_tokens` | `["#noreview", "[skip-review]"]` | Prompt opt-out tokens (plus `#noworktree` / `[skip-worktree]` and `#nogh` / `[skip-gh]`). |

## Running the Test Suite

```bash
python -m unittest discover -s tests -v
```

## License

MIT
