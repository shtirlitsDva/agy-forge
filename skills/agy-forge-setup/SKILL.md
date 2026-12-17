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
4. **Stacks & build systems** — scan top-level / project markers for polyglot repos (`*.cpp`/`*.h`/`CMakeLists.txt`/`*.vcxproj`, `*.cs`/`*.csproj`/`*.sln`, `pyproject.toml`, `package.json`, `Cargo.toml`, `go.mod`) and check whether the environment exposes build-queue MCP tools (e.g. `compile_check`, `request_build`).
5. If GitHub remote exists, inspect via `gh`:
   - `gh auth status`
   - `gh repo view --json defaultBranchRef,rebaseMergeAllowed,squashMergeAllowed,mergeCommitAllowed,viewerPermission`
   - `gh label list --search agy-discovered`

## Step 2: Recommend & Confirm in ONE Compact Question

Do **not** ask 10 separate questions. Based on Step 1's findings, present a single
`ask_question` call (2–3 crisp multiple-choice questions max):

1. **Allowance level & workflow preset:**
   - `(Recommended) Strict Forge (GitHub)` — `level: "strict"`, worktrees required, GH Issue + Draft PR + auto-merge + sub-issues + silent `agy-discovered` filing + adversarial review gate.
   - `Polyglot / Scoped` — different `level` (`strict` / `user_mandated` / `free`) and granular `build` permissions per path glob in `scopes[]` (e.g., C++ `strict` with queue-only builds, .NET `free` or `user_mandated` allowing manual `dotnet build` while still requiring a passing compile check before stopping).
   - `Team PR Review (no auto-merge)` — `level: "strict"`, marks PR Ready and waits for human/CI merge (`pr_auto_merge: false`).
   - `User-Mandated / Relaxed` — `level: "user_mandated"` (gates off unless explicitly configured or requested in the prompt via `#strict`, `#review`, `#worktree`, `#gh`, or `#localbuild`) or `level: "free"`.
2. **Merge strategy & base branch** (only if GitHub repo):
   - Auto-detected recommended strategy from `gh repo view` (`rebase` / `squash` / `merge`) and base branch (`auto` / `dev` / `main` / `master`).
3. **Build verification & tracking:**
   - Whether each detected stack should require compile verification before `Stop` (`build.required: true`) via MCP build tools and/or local build commands, and whether to commit `.agy-forge.json` (shared) vs add it to `.git/info/exclude` (local-only).

## Step 3: Apply Configuration

1. Write `<repo_root>/.agy-forge.json` (only include settings relevant to the repo; omitted keys inherit strict defaults from plugin `settings.json`).
   > **Note:** `PreToolUse` automatically permits writing `.agy-forge.json` when the user requested `agy-forge-setup` / `agy-forge` configuration.
2. If this is a GitHub repo and `workflow.file_unrelated_issues` is `true`, ensure the label exists:
   ```bash
   gh label create "<unrelated_issue_label>" --color "FBCA04" --description "Unrelated issue discovered by an Antigravity agent during work or review" --force
   ```
3. If the user chose local-only tracking, append `.agy-forge.json` to `.git/info/exclude` (avoiding dirtying `.gitignore`).

### Full `.agy-forge.json` Schema Reference (v2.2)

```json
{
  "enabled": true,
  "level": "strict",
  "require_review": true,
  "max_rounds": 4,
  "reviewer_model": "inherit",
  "enforce_reviewer_model_tier": true,
  "reviewer_blocked_models": ["flash", "flash_lite", "flash-lite", "hydrogen", "haiku", "mini", "nano", "lite"],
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
  },
  "build": {
    "mode": "free",
    "required": false,
    "blocked_local_commands": [],
    "blocked_local_patterns": [],
    "allowed_local_commands": [],
    "allowed_local_patterns": [],
    "required_commands": [],
    "mcp_tools": [],
    "instructions": ""
  },
  "scopes": [
    {
      "name": "cpp",
      "paths": ["**/*.cpp", "**/*.c", "**/*.h", "**/*.hpp", "**/*.vcxproj", "**/CMakeLists.txt"],
      "level": "strict",
      "build": {
        "mode": "strict",
        "required": true,
        "blocked_local_commands": ["msbuild", "cmake --build", "devenv", "nmake"],
        "mcp_tools": ["compile_check", "request_build"],
        "instructions": "Never run local C++ builds. Submit builds via the build-queue MCP tool (`compile_check` / `request_build`)."
      }
    },
    {
      "name": "dotnet",
      "paths": ["**/*.cs", "**/*.csproj", "**/*.sln", "**/*.xaml"],
      "level": "user_mandated",
      "build": {
        "mode": "free",
        "required": true,
        "allowed_local_commands": ["dotnet build", "dotnet test"],
        "allowed_local_patterns": ["msbuild.*\\.csproj"],
        "mcp_tools": ["compile_check", "request_build"],
        "instructions": "Verify .NET compilation before stopping via `dotnet build` / `dotnet test` OR the build-queue MCP tool (`compile_check` / `request_build`)."
      }
    }
  ]
}
```

#### Allowance Levels (`level` & `build.mode`)
- `"strict"` (default): full workflow + adversarial review gates; for `build.mode`, local blocked commands are always denied and `build.required: true` accepts only `mcp_tools` (or explicit `required_commands`).
- `"user_mandated"`: workflow/review gates default off unless explicitly enabled in config or mandated in the prompt (`#strict`, `#review`, `#worktree`, `#gh`); for `build.mode`, blocked local commands are denied unless the user explicitly authorizes local builds (`#localbuild`, `[allow-local-build]`, `"build locally"`, etc.).
- `"free"`: workflow/review gates off unless explicitly overridden (`#strict` / `#review`); for `build.mode`, local builds are allowed and satisfy `build.required: true` alongside `mcp_tools`.
- When edits touch multiple scopes, the **most restrictive** scope level wins (`strict > user_mandated > free`), and every modified scope with `build.required: true` must pass its build verification.

#### Model-Tier Enforcement (Gemini 4 Neon Minimum — NEVER Hydrogen / Lighter Models)
- **Reviews MUST run on Gemini 4 Neon at minimum** (or **Gemini 4 Carbon** / equivalent frontier reasoning tier — `Model: "inherit"` on Neon/Carbon or `"pro"` in `invoke_subagent`; omit `model` or pin `Gemini 4 Neon` / `Gemini 4 Carbon` in `swarm`).
- **Lighter models (`Gemini 4 Hydrogen`, `flash`, `flash_lite`, `haiku`, `mini`, `nano`) are strictly restricted to simple, mechanical tasks ONLY** — never reviewing complex code, auditing specs/plans, or performing adversarial/security/architecture reviews.
- **`enforce_reviewer_model_tier: true` (default):** stays active across all allowance levels (`strict`, `user_mandated`, `free`) — `PreToolUse` deterministically blocks lighter-model reviewers in `invoke_subagent` and `swarm`, and `Stop` rejects lighter-model verdicts. Never set `reviewer_model` to a lighter model or disable `enforce_reviewer_model_tier` during setup unless explicitly instructed by the user.

## Step 4: Confirm Cleanly

Report the written `.agy-forge.json` path, active effective rules in a compact 4-line summary, and whether the `agy-discovered` label is ready.
