# agy-forge

A global plugin for **Google Antigravity** (CLI, App, and IDE) that enforces a disciplined engineering workflow and a **deterministic, zero-sycophancy adversarial code & plan-adherence review loop**.

## Why?

Prompt rules alone ("please review your code before finishing") are probabilistic — after 25+ tool calls, an agent can forget, rubber-stamp its own work, or skip plan phases. `agy-forge` pairs an always-on rule and adversarial reviewer skill with **Antigravity lifecycle hooks** (`PreInvocation`, `PreToolUse`, `PostToolUse`, `Stop`) so code changes cannot finish without a verified passing verdict from a fresh, read-only adversarial subagent.

## What It Enforces

- **Deterministic `Stop` gate:** Blocks turn completion (`{"decision": "continue"}`) whenever non-doc code files changed in the current turn without a transcript-verified `PASS` verdict (`high == 0`, `medium == 0`, `plan_gaps == 0`) from an `adversarial-reviewer` subagent spawned *after* the last code edit.
- **Two-axis adversarial audit (`skills/adversarial-review/SKILL.md`):**
  1. **Plan & Spec Adherence Matrix:** Grades every phase, deliverable, and acceptance criterion (`IMPLEMENTED`, `PARTIAL`, `MISSING`, `STUBBED / FAKE`). Any missing/incomplete/stubbed item is automatically `HIGH`.
  2. **Programming Correctness & Architecture:** Checks logic bugs, realistic edge cases, regressions, weak tests, and shortcuts with `file:line` and execution proof — calibrated to real impact and threat model so reviews converge instead of chasing contrived theoretical nitpicks.
- **Convergence & common-sense LOW policy:** Round 1 fixes concrete low-risk LOWs (declining purely stylistic/speculative churn with a 1-line rationale); Round 2+ freezes new stylistic/speculative LOWs and forbids goalpost-moving so review loops converge cleanly.
- **Read-only reviewer boundary (`PreToolUse`):** Deterministically denies `write_file`/`edit_file` inside the `adversarial-reviewer` subagent and prevents tampering with `.state/` files.
- **Worktree & merge aware (`pass_seal`):** After a valid `PASS`, clean `git commit`, `git push`, `gh pr merge`, `git pull --ff-only`, `git fetch && git merge --ff-only origin/<branch>`, and `git worktree remove` (sibling or nested `.worktrees/`) do **not** trigger redundant review rounds — while any post-PASS code edit, shell mutation, conflict-resolution change, or file deletion immediately re-arms the gate.
- **Multi-agent shared-`cwd` & worktree isolation:**
  - Every agent can start with `cwd` in the shared main checkout (`dev`/`master`) while working in its own sibling or nested worktree (`git worktree add`).
  - Clean remote fast-forward pulls on the shared main checkout (before, during, or after review) never pollute another agent's fingerprint or break an in-flight `PASS` verdict, while local commits, shell-only worktree edits, and pre-`PASS` worktree deletions remain strictly gated.
  - Provably read-only sessions (e.g., an agent reviewing `dev` while peers land commits) are never falsely blocked.
  - Pure docs-only edits (`.md`, `.txt`, `.rst`, images, `README`, `LICENSE`, `CHANGELOG`) are excluded, while build/dependency `.txt` files (`CMakeLists.txt`, `requirements*.txt`, `constraints*.txt`, `pip*.txt`) remain gated.
  - Bounded by configurable `max_rounds` (default `4`, scoped per review cycle so sequential issues in one turn each get a full review budget).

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
- agy-forge (enabled, 1.0.0)
    Components: 1 skill, 1 rule, 1 hook
```

> **Note:** `hooks.json` invokes `python hooks/review_gate.py` (Python 3.10+, pure stdlib, zero third-party packages). If your system exposes `python3` instead of `python`, adjust the command in `hooks.json`.

## Configuration (`settings.json`)

| Key | Default | Description |
| :--- | :--- | :--- |
| `enabled` | `true` | Master enable/disable switch (`agy plugin disable agy-forge` also works). |
| `max_rounds` | `4` | Max review rounds / gate blocks per review cycle before escalating unresolved blockers to the user. |
| `doc_extensions` | `[".md", ".txt", ...]` | File extensions excluded as documentation. |
| `doc_basenames` | `["readme", "license", ...]` | Extensionless doc filenames excluded. |
| `code_file_patterns` | `["cmakelists.txt", "requirements*.txt", ...]` | Glob patterns always treated as code even if their extension is in `doc_extensions`. |
| `ignore_path_prefixes` | `[".git/", ".venv/", "node_modules/", ...]` | Path segments ignored by change detection. |
| `skip_tokens` | `["#noreview", "[skip-review]"]` | Prompt opt-out tokens for throwaway edits. |
| `reviewer_model` | `"inherit"` | Model hint passed to `invoke_subagent` (`"inherit"`, `"pro"`, etc.). |
| `fail_on_plan_gaps` | `true` | Require `plan_gaps == 0` for `PASS`. |
| `block_reviewer_writes` | `true` | Deny `write_file`/`edit_file` inside `adversarial-reviewer` subagents via `PreToolUse`. |

## Running the Test Suite

```bash
python -m unittest discover -s tests -v
```

## License

MIT
