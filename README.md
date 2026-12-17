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

- **Allowance levels & per-stack scopes (`strict` | `user_mandated` | `free`):** Configure different strictness levels per path glob in `scopes[]` (e.g., `strict` for native C++, `user_mandated` or `free` for .NET or scripts). When an edit touches multiple scopes, the most restrictive level wins.
- **Granular per-scope build permissions & compile verification (`PreToolUse` + `Stop`):**
  - `PreToolUse(run_command)` blocks forbidden local build commands in `strict` scopes (e.g., blocking local `msbuild` / `cmake --build` while allowing manual `dotnet build` / `dotnet test` or `msbuild *.csproj` carve-outs), without falsely blocking `git commit -m "msbuild"` or `rg msbuild`.
  - `Stop` build-check gate enforces `build.required: true` per modified scope — verifying a passing MCP build tool call (e.g., `compile_check` / `request_build`) and/or permitted local build command succeeded *after* the latest code edit, injecting `build.instructions` so agents never stop silently with compilation errors.
- **Protected-branch worktree guard (`PreToolUse`):** Deterministically denies non-doc code edits directly on protected branches (`main`, `master`, `dev`, `develop`) in the main checkout (`workflow.require_worktree: true`), honoring per-scope allowance levels while allowing docs-only edits, unborn HEAD repos, and feature branches.
- **Deterministic adversarial review `Stop` gate:** Blocks turn completion whenever non-doc code changed without a transcript-verified `PASS` verdict (`high == 0`, `medium == 0`, `plan_gaps == 0`) from a fresh read-only `adversarial-reviewer` subagent spawned *after* the last code edit.
- **Deterministic GitHub workflow `Stop` gate (strict default on GitHub repos):**
  - Verifies a real GitHub Issue on the repo's `owner/repo` (`gh issue create` or `gh issue view` for an existing `#N`).
  - Supports native **GitHub sub-issues** for large/multi-phase features (`workflow.use_sub_issues: true`).
  - Verifies a real GitHub PR on the repo's `owner/repo` (`gh pr create` / `view` / `merge`) and ensures Draft PRs are finalized (`gh pr ready` / `gh pr merge`) when `pr_auto_merge: true`.
  - Parses `unrelated_issues` from the reviewer's verdict JSON (never blocking `PASS`) and verifies they are deduplicated and filed as labeled GitHub Issues (`agy-discovered`) before stopping.
- **Calibrated two-axis adversarial audit (`skills/adversarial-review/SKILL.md`):**
  1. **Plan & Spec Adherence Matrix:** Grades every phase, deliverable, and acceptance criterion (`IMPLEMENTED`, `PARTIAL`, `MISSING`, `STUBBED / FAKE`). Any missing/incomplete/stubbed item is automatically `HIGH`.
  2. **Programming Correctness & Architecture:** Checks logic bugs, realistic edge cases, regressions, and weak tests — grounded in realistic impact and threat model with Round 2+ convergence discipline (LOW freeze & no goalpost-moving).
- **Reviewer model-tier guard (`PreToolUse` + `Stop`):** Reviews **MUST** run on **Gemini 4 Neon at minimum** (or **Gemini 4 Carbon** / equivalent frontier reasoning model). Lighter models (`Gemini 4 Hydrogen`, `flash`, `flash_lite`, `haiku`, `mini`, `nano`) are strictly limited to simple, mechanical tasks only — never reviewing complex code. `PreToolUse` (`invoke_subagent` and `swarm`) deterministically blocks launching or switching any reviewer/auditor onto a lighter model, and `Stop` refuses to accept a `PASS` verdict from a lighter-model reviewer.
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
- agy-forge (enabled, 2.2.0)
    Components: 3 skills, 1 rule, 1 hook
```

> **Note:** `hooks.json` invokes `python hooks/review_gate.py` (Python 3.10+, pure stdlib, zero third-party packages). If your system exposes `python3` instead of `python`, adjust the command in `hooks.json`.

## Per-Repo Configuration (`.agy-forge.json` & `agy-forge-setup`)

Global defaults live in `settings.json` (strict by default). To customize any repository, ask your agent to run the **`agy-forge-setup`** skill, or place `.agy-forge.json` (or `.gemini/agy-forge.json`) in the repository root:

```json
{
  "enabled": true,
  "level": "strict",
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
  },
  "scopes": [
    {
      "name": "cpp",
      "paths": ["**/*.cpp", "**/*.h", "**/*.vcxproj", "**/CMakeLists.txt"],
      "level": "strict",
      "build": {
        "mode": "strict",
        "required": true,
        "blocked_local_commands": ["msbuild", "cmake --build", "devenv"],
        "mcp_tools": ["compile_check", "request_build"],
        "instructions": "Never run local C++ builds; submit via build-queue MCP (`compile_check` / `request_build`)."
      }
    },
    {
      "name": "dotnet",
      "paths": ["**/*.cs", "**/*.csproj", "**/*.sln"],
      "level": "user_mandated",
      "build": {
        "mode": "free",
        "required": true,
        "allowed_local_commands": ["dotnet build", "dotnet test"],
        "allowed_local_patterns": ["msbuild.*\\.csproj"],
        "mcp_tools": ["compile_check", "request_build"],
        "instructions": "Verify .NET compilation before stopping via `dotnet build` / `dotnet test` OR build-queue MCP (`compile_check` / `request_build`)."
      }
    }
  ]
}
```

### Allowance Levels (`level` & `build.mode`)

| Level | Workflow & Review (`level`) | Build Commands & Gate (`build.mode`) |
| :--- | :--- | :--- |
| `"strict"` (default) | Worktree guard, adversarial review, and GitHub workflow all enforced. | Blocked local build commands are always denied; `build.required: true` requires configured `mcp_tools` (or explicit `required_commands`). |
| `"user_mandated"` | Gates off unless explicitly enabled in config or mandated in prompt (`#strict`, `#review`, `#worktree`, `#gh`). | Blocked local build commands denied unless user authorizes (`#localbuild`, `"build locally"`, etc.); `build.required: true` accepts `mcp_tools` (or local builds when authorized). |
| `"free"` | Gates off unless explicitly overridden (`#strict` / `#review`). | Local build commands allowed; `build.required: true` accepts either `mcp_tools` or configured local build commands. |

### Configuration Reference

| Key | Default | Description |
| :--- | :--- | :--- |
| `enabled` | `true` | Master enable/disable switch (can also be overridden per repo). |
| `level` | `"strict"` | Top-level allowance level (`"strict"`, `"user_mandated"`, or `"free"`). |
| `require_review` | `true` | Whether adversarial review Stop gate is active under `"strict"` (or explicitly overridden per scope). |
| `max_rounds` | `4` | Max review rounds / gate blocks per review cycle before escalating to the user. |
| `reviewer_model` | `"inherit"` | Recommended `invoke_subagent` `Model` for `adversarial-reviewer` (`"inherit"` on Neon/Carbon or `"pro"`). Automatically sanitized back to `"inherit"` if set to a blocked lighter model while `enforce_reviewer_model_tier: true`. |
| `enforce_reviewer_model_tier` | `true` | Deterministically blocks lighter-model reviewers in `PreToolUse` (`invoke_subagent`, `swarm`) and rejects lighter-model verdicts in `Stop`. |
| `reviewer_blocked_models` | `["flash", "flash_lite", "flash-lite", "hydrogen", "haiku", "mini", "nano", "lite"]` | Token-matched lighter model identifiers forbidden for code/spec/architecture/adversarial reviews (mechanical tasks remain permitted). |
| `build` | `{mode: "free", required: false, ...}` | Top-level build policy (`mode`, `required`, `blocked_local_commands`, `blocked_local_patterns`, `allowed_local_commands`, `allowed_local_patterns`, `required_commands`, `mcp_tools`, `instructions`). |
| `scopes` | `[]` | Array of path-glob scopes (`name`, `paths`, optional `level`, `require_review`, `workflow`, `build`). Most restrictive matched scope wins. |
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
| `skip_tokens` | `["#noreview", "[skip-review]"]` | Prompt opt-out tokens (plus `#noworktree`, `#nogh`, `#nobuild`, `#localbuild`, `#strict`, `#review`). |

## Running the Test Suite

```bash
python -m unittest discover -s tests -v
```

## License

MIT
