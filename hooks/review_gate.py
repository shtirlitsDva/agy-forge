"""Deterministic lifecycle hook engine for the Antigravity adversarial-review plugin.

Enforces a hostile adversarial code + plan-adherence review loop across all
Antigravity agents (CLI, App, IDE) using Antigravity's native hook contract:
- PreInvocation: initializes/resets turn baseline ONLY when a new USER_EXPLICIT
  turn starts (never on subagent/task wakeups or Stop continuations); stamps
  newly arrived verified reviewer verdicts with the live code fingerprint.
- PreToolUse (write_file|edit_file|run_command|invoke_subagent|swarm): denies
  file mutations inside the read-only adversarial reviewer subagent, denies
  tampering with gate state files / unauthorized `.agy-forge.json`, enforces
  worktree & build-mode guards, and denies spawning/assigning reviewer or
  auditor subagents/swarm workers on forbidden lighter models (Hydrogen / flash
  / flash_lite / etc.). Always emits explicit {"decision": "allow"} when
  permitting a tool call.
- PostToolUse (write_file|edit_file|invoke_subagent|run_command): records
  successful code edits (ignoring failed tool calls), tracks agent-owned git
  worktrees, and captures spawn-time code fingerprints for verified
  adversarial-reviewer subagent launches.
- Stop: blocks termination (decision: "continue") whenever non-doc code files
  changed in the current turn without a verified, transcript-backed passing
  hostile subagent verdict (HIGH == 0, MEDIUM == 0, plan_gaps == 0) matching
  both spawn-time and live code fingerprints, up to settings.max_rounds.

Pure Python stdlib (no external dependencies). Always exits 0 with valid JSON
on stdout (fails open on unexpected internal errors).
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import secrets
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = PLUGIN_ROOT / "settings.json"
STATE_DIR = PLUGIN_ROOT / ".state"
EMPTY_TREE_SHA = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
REPO_CONFIG_RELPATHS = (".agy-forge.json", ".gemini/agy-forge.json")

DEFAULT_WORKFLOW_SETTINGS: dict[str, Any] = {
    "require_worktree": True,
    "protected_branches": ["main", "master", "dev", "develop"],
    "base_branch": "auto",
    "worktree_root": "../",
    "require_github_issue": True,
    "require_github_pr": True,
    "pr_draft_during_review": True,
    "pr_auto_merge": True,
    "pr_merge_strategy": "rebase",
    "pr_review_comments": True,
    "use_sub_issues": True,
    "file_unrelated_issues": True,
    "unrelated_issue_label": "agy-discovered",
    "github_remote": "origin",
    "allow_no_github_fallback": True,
}

DEFAULT_BUILD_POLICY: dict[str, Any] = {
    "mode": "free",
    "required": False,
    "blocked_local_commands": [],
    "blocked_local_patterns": [],
    "allowed_local_commands": [],
    "allowed_local_patterns": [],
    "required_commands": [],
    "mcp_tools": [],
    "instructions": "",
}

VALID_LEVELS: tuple[str, ...] = ("strict", "user_mandated", "free")
LEVEL_RANK: dict[str, int] = {"free": 0, "user_mandated": 1, "strict": 2}
GATED_WORKFLOW_KEYS: tuple[str, ...] = (
    "require_worktree",
    "require_github_issue",
    "require_github_pr",
    "file_unrelated_issues",
)

DEFAULT_SETTINGS: dict[str, Any] = {
    "enabled": True,
    "level": "strict",
    "require_review": True,
    "max_rounds": 4,
    "workflow": dict(DEFAULT_WORKFLOW_SETTINGS),
    "build": dict(DEFAULT_BUILD_POLICY),
    "scopes": [],
    "doc_extensions": [
        ".md",
        ".mdx",
        ".markdown",
        ".txt",
        ".rst",
        ".adoc",
        ".pdf",
        ".docx",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".svg",
        ".webp",
        ".ico",
    ],
    "doc_basenames": [
        "readme",
        "license",
        "licence",
        "changelog",
        "authors",
        "notice",
        "copying",
    ],
    "code_file_patterns": [
        "cmakelists.txt",
        "requirements*.txt",
        "constraints*.txt",
        "pip*.txt",
    ],
    "ignore_path_prefixes": [
        ".git/",
        ".venv/",
        "venv/",
        "node_modules/",
        "__pycache__/",
        ".pytest_cache/",
        ".mypy_cache/",
        ".ruff_cache/",
    ],
    "skip_tokens": ["#noreview", "[skip-review]"],
    "reviewer_role_keywords": [
        "adversarial",
        "hostile",
        "code reviewer",
        "review auditor",
    ],
    "reviewer_type_names": ["adversarial-reviewer"],
    "reviewer_model": "inherit",
    "enforce_reviewer_model_tier": True,
    "reviewer_blocked_models": [
        "flash",
        "flash_lite",
        "flash-lite",
        "hydrogen",
        "haiku",
        "mini",
        "nano",
        "lite",
    ],
    "fail_on_plan_gaps": True,
    "block_reviewer_writes": True,
}

REVIEWER_SENTINEL = "[ADVERSARIAL_REVIEW_TASK]"
VERDICT_NAMED_FENCE_RE = re.compile(
    r"```adversarial-review-verdict\s*(.*?)\s*```",
    re.DOTALL | re.IGNORECASE,
)
VERDICT_JSON_FENCE_RE = re.compile(
    r"```json\s*(\{.*?\})\s*```",
    re.DOTALL | re.IGNORECASE,
)
SUBAGENT_CREATED_RE = re.compile(
    r"Created the following subagent:\s*(\{.*?\})",
    re.DOTALL,
)
SUBAGENT_MSG_HEADER_RE = re.compile(
    r"\[Message\]\s+timestamp=\S+\s+sender=(\S+)\s+priority=\S+\s+content=(.*)",
    re.DOTALL,
)
GH_ISSUE_URL_RE = re.compile(
    r"https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/issues/(\d+)\b",
    re.IGNORECASE,
)
GH_PR_URL_RE = re.compile(
    r"https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/pull/(\d+)\b",
    re.IGNORECASE,
)
USER_ISSUE_REF_RE = re.compile(
    r"(?:https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/issues/(\d+)\b|(?<![A-Za-z0-9_])#(\d+)\b)",
    re.IGNORECASE,
)


def _normalize_level(val: Any, default: str = "strict") -> str:
    if isinstance(val, str):
        low = val.strip().lower()
        if low in VALID_LEVELS:
            return low
    return default


def _normalize_build_policy(raw: Any, base: dict[str, Any] | None = None) -> dict[str, Any]:
    """Normalize a build policy dict against DEFAULT_BUILD_POLICY or an inherited base policy."""
    src = base if isinstance(base, dict) else DEFAULT_BUILD_POLICY
    out: dict[str, Any] = {
        "mode": _normalize_level(src.get("mode"), "free"),
        "required": bool(src.get("required", False)),
        "blocked_local_commands": list(src.get("blocked_local_commands") or []),
        "blocked_local_patterns": list(src.get("blocked_local_patterns") or []),
        "allowed_local_commands": list(src.get("allowed_local_commands") or []),
        "allowed_local_patterns": list(src.get("allowed_local_patterns") or []),
        "required_commands": list(src.get("required_commands") or []),
        "mcp_tools": list(src.get("mcp_tools") or []),
        "instructions": str(src.get("instructions") or "").strip(),
    }
    if not isinstance(raw, dict):
        return out
    if "mode" in raw and raw["mode"] is not None:
        out["mode"] = _normalize_level(raw["mode"], out["mode"])
    if isinstance(raw.get("required"), bool):
        out["required"] = raw["required"]
    for list_k in (
        "blocked_local_commands",
        "blocked_local_patterns",
        "allowed_local_commands",
        "allowed_local_patterns",
        "required_commands",
        "mcp_tools",
    ):
        if isinstance(raw.get(list_k), list):
            out[list_k] = [str(x).strip() for x in raw[list_k] if isinstance(x, str) and x.strip()]
    if isinstance(raw.get("instructions"), str):
        out["instructions"] = raw["instructions"].strip()
    return out


def _normalize_build_overrides(raw: Any) -> dict[str, Any]:
    """Extract only explicitly provided, type-validated keys for a scope's build override."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    if isinstance(raw.get("mode"), str) and raw["mode"].strip().lower() in VALID_LEVELS:
        out["mode"] = raw["mode"].strip().lower()
    if isinstance(raw.get("required"), bool):
        out["required"] = raw["required"]
    for list_k in (
        "blocked_local_commands",
        "blocked_local_patterns",
        "allowed_local_commands",
        "allowed_local_patterns",
        "required_commands",
        "mcp_tools",
    ):
        if isinstance(raw.get(list_k), list):
            out[list_k] = [str(x).strip() for x in raw[list_k] if isinstance(x, str) and x.strip()]
    if isinstance(raw.get("instructions"), str):
        out["instructions"] = raw["instructions"].strip()
    return out


def _normalize_workflow_overrides(raw: Any) -> dict[str, Any]:
    """Extract only explicitly provided, type-validated workflow keys for a scope."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for k, default_val in DEFAULT_WORKFLOW_SETTINGS.items():
        if k not in raw or raw[k] is None:
            continue
        val = raw[k]
        if isinstance(default_val, bool):
            if isinstance(val, bool):
                out[k] = val
        elif isinstance(default_val, int):
            if isinstance(val, int) and not isinstance(val, bool):
                out[k] = val
        elif isinstance(default_val, list):
            if isinstance(val, list):
                out[k] = [str(x) for x in val if isinstance(x, str) and x]
        elif isinstance(default_val, str):
            if isinstance(val, str) and val.strip():
                out[k] = val.strip()
    return out


def _normalize_scopes(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        raw_paths = item.get("paths")
        if not isinstance(raw_paths, list):
            continue
        paths = [str(p).strip() for p in raw_paths if isinstance(p, str) and p.strip()]
        if not paths:
            continue
        name = str(item.get("name") or "").strip() or f"scope-{idx + 1}"
        level = _normalize_level(item.get("level"), "")
        req_rev = item.get("require_review") if isinstance(item.get("require_review"), bool) else None
        wf_ov = _normalize_workflow_overrides(item.get("workflow"))
        build_ov = _normalize_build_overrides(item.get("build"))
        out.append(
            {
                "name": name,
                "paths": paths,
                "level": level,
                "require_review": req_rev,
                "workflow": wf_ov,
                "build": build_ov,
            }
        )
    return out


def _merge_typed_settings(
    base: dict[str, Any],
    raw: Any,
    *,
    track_explicit: bool = True,
) -> dict[str, Any]:
    """Deep-merge raw settings dict into a typed schema dict, ignoring null/wrong-typed overrides."""
    merged: dict[str, Any] = {}
    for k, v in base.items():
        if k == "scopes":
            merged[k] = _normalize_scopes(v)
        elif k == "build":
            merged[k] = _normalize_build_policy(v)
        elif isinstance(v, dict):
            merged[k] = dict(v)
        elif isinstance(v, list):
            merged[k] = list(v)
        else:
            merged[k] = v

    explicit_wf: set[str] = {str(k) for k in (base.get("_explicit_workflow_keys") or []) if isinstance(k, str)}
    explicit_req_rev = bool(base.get("_explicit_require_review", False))

    if not isinstance(raw, dict):
        merged["_explicit_workflow_keys"] = sorted(explicit_wf)
        merged["_explicit_require_review"] = explicit_req_rev
        return merged

    is_premerged = "_explicit_workflow_keys" in raw
    if isinstance(raw.get("_explicit_workflow_keys"), list):
        explicit_wf.update(str(k) for k in raw["_explicit_workflow_keys"] if isinstance(k, str))
    if raw.get("_explicit_require_review") is True:
        explicit_req_rev = True

    for key, default_val in DEFAULT_SETTINGS.items():
        if key not in raw or raw[key] is None:
            continue
        val = raw[key]
        if key == "level":
            merged["level"] = _normalize_level(val, merged.get("level", "strict"))
        elif key == "scopes":
            if isinstance(val, list):
                merged["scopes"] = _normalize_scopes(val)
        elif key == "build":
            if isinstance(val, dict):
                merged["build"] = _normalize_build_policy(val, merged.get("build"))
        elif key == "workflow":
            if isinstance(val, dict):
                cur_wf = merged.get("workflow") if isinstance(merged.get("workflow"), dict) else dict(DEFAULT_WORKFLOW_SETTINGS)
                wf_ov = _normalize_workflow_overrides(val)
                cur_wf.update(wf_ov)
                merged["workflow"] = cur_wf
                if track_explicit and not is_premerged:
                    explicit_wf.update(wf_ov.keys())
        elif isinstance(default_val, bool):
            if isinstance(val, bool):
                merged[key] = val
                if key == "require_review" and track_explicit and not is_premerged:
                    explicit_req_rev = True
        elif isinstance(default_val, int):
            if isinstance(val, int) and not isinstance(val, bool):
                merged[key] = val
        elif isinstance(default_val, list):
            if isinstance(val, list):
                merged[key] = [str(x) for x in val if isinstance(x, str) and x]
        elif isinstance(default_val, str):
            if isinstance(val, str) and val.strip():
                merged[key] = val.strip()

    merged["_explicit_workflow_keys"] = sorted(explicit_wf)
    merged["_explicit_require_review"] = explicit_req_rev
    return merged


def load_settings(settings_path: Path = SETTINGS_PATH) -> dict[str, Any]:
    merged = _merge_typed_settings(DEFAULT_SETTINGS, None, track_explicit=False)
    try:
        if settings_path.is_file():
            raw = json.loads(settings_path.read_text(encoding="utf-8"))
            merged = _merge_typed_settings(DEFAULT_SETTINGS, raw, track_explicit=False)
    except Exception:
        pass
    return merged


def _is_linked_worktree(repo_root: str) -> bool:
    if not repo_root:
        return False
    return os.path.isfile(os.path.join(repo_root, ".git"))


def _resolve_main_repo_root(path_or_cwd: str, timeout: float = 2.0) -> str:
    """Resolve the main repository root (even when given a linked worktree path)."""
    if not path_or_cwd:
        return ""
    root = git_repo_root(path_or_cwd, timeout=timeout)
    if not root:
        return ""
    if _is_linked_worktree(root):
        common = git_common_dir(root, timeout=timeout)
        if common and os.path.basename(common.rstrip("/\\")).lower() == ".git":
            parent = os.path.dirname(common.rstrip("/\\"))
            if parent and os.path.isdir(parent):
                return _resolve_abs(parent)
    return _resolve_abs(root)


def load_effective_settings(
    base_settings: dict[str, Any],
    cwd_or_repo: str,
    timeout: float = 2.0,
) -> dict[str, Any]:
    """Deep-merge optional per-repo `.agy-forge.json` (from the main repo root) over global settings."""
    merged = _merge_typed_settings(DEFAULT_SETTINGS, base_settings)
    if not cwd_or_repo:
        return merged
    main_root = _resolve_main_repo_root(cwd_or_repo, timeout=timeout)
    if not main_root:
        return merged
    for rel in REPO_CONFIG_RELPATHS:
        cfg_path = Path(main_root) / rel
        try:
            if cfg_path.is_file():
                raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return _merge_typed_settings(merged, raw)
        except Exception:
            pass
    return merged


def _is_repo_config_path(target_path: str, cwd: str) -> bool:
    abs_p = _resolve_abs(target_path, cwd)
    if not abs_p:
        return False
    norm = _norm_posix(abs_p).lower()
    return (
        norm == ".agy-forge.json"
        or norm.endswith("/.agy-forge.json")
        or norm.endswith("/.gemini/agy-forge.json")
    )


def _user_authorized_config_edit(last_user_input: str, latest_user_text: str) -> bool:
    """Require explicit agy-forge setup/config intent (never bare repo-name mentions; PR2 MEDIUM-5)."""
    combined = f"{last_user_input or ''} {latest_user_text or ''}".lower()
    if any(
        tok in combined
        for tok in ("agy-forge-setup", ".agy-forge.json", "agy-forge.json", "forge-setup", "forge setup")
    ):
        return True
    config_intent_words = (
        "setup",
        "set up",
        "config",
        "configure",
        "configuration",
        "setting",
        "settings",
        "override",
        "disable",
        "enable",
    )
    if ("agy-forge" in combined or "forge" in combined) and any(w in combined for w in config_intent_words):
        return True
    return False


_GH_EXIT_CODE_RE = re.compile(r"(?m)^\s*Command exited with code\s+(-?\d+)\b", re.IGNORECASE)
_PS_VAR_ASSIGN_RE = re.compile(r"^\$[A-Za-z_][A-Za-z0-9_]*=$")
BG_TASK_ID_RE = re.compile(r"Tool is running as a background task with task id:\s*(\S+)", re.IGNORECASE)
BG_TASK_FINISHED_RE = re.compile(r'Task id\s+"([^"]+)"\s+finished with result:(.*)', re.DOTALL | re.IGNORECASE)


def _extract_command_exit_code(output_text: str) -> int | None:
    """Extract numeric exit code from a run_command output header (before `Command output:`), or None."""
    if not output_text:
        return None
    header = output_text.split("Command output:", 1)[0]
    m = _GH_EXIT_CODE_RE.search(header)
    if not m:
        return None
    return int(m.group(1))


def _gh_command_failed(output_text: str) -> bool:
    """Return True if a run_command GENERIC header reported a non-zero exit code (PR2 HIGH-1 / R2 MEDIUM-1)."""
    code = _extract_command_exit_code(output_text)
    return code is not None and code != 0


def _main_repo_from_common_dir(common_dir: str, timeout: float = 2.0) -> str:
    if not common_dir:
        return ""
    norm_c = common_dir.rstrip("/\\")
    if os.path.basename(norm_c).lower() == ".git":
        parent = os.path.dirname(norm_c)
        if parent and os.path.isdir(parent):
            return _resolve_main_repo_root(parent, timeout=timeout)
    return ""


def _resolve_wt_main_root(
    wt_entry: dict[str, Any] | None,
    fallback_main_root: str,
    timeout: float = 4.0,
) -> str:
    """Resolve a worktree's owning main repo root from its common_dir, falling back to fallback_main_root."""
    common_dir = str((wt_entry or {}).get("common_dir") or "")
    if common_dir:
        resolved = _main_repo_from_common_dir(common_dir, timeout=timeout)
        if resolved:
            return resolved
    return fallback_main_root


def _infer_active_repo_root(
    state: dict[str, Any],
    scan: dict[str, Any] | None,
    cwd: str,
    timeout: float = 2.0,
) -> str:
    """Resolve the active main repo root even when cwd is a non-git parent directory or after worktree removal (PR2 MEDIUM-3 / R2 MEDIUM-2)."""
    base_root = str((state.get("baseline") or {}).get("repo_root") or "")
    main_root = _resolve_main_repo_root(base_root or cwd, timeout=timeout)
    if main_root:
        return main_root
    seal = state.get("pass_seal") if isinstance(state.get("pass_seal"), dict) else None
    if seal:
        seal_main = str((seal.get("main_repo") or {}).get("repo_root") or "")
        if seal_main:
            res = _resolve_main_repo_root(seal_main, timeout=timeout)
            if res:
                return res
        for wt_k, wt_v in (seal.get("worktree_seals") or {}).items():
            cand = str((wt_v or {}).get("repo_root") or wt_k)
            res = _resolve_main_repo_root(cand, timeout=timeout)
            if res:
                return res
            res_c = _main_repo_from_common_dir(str((wt_v or {}).get("common_dir") or ""), timeout=timeout)
            if res_c:
                return res_c
        for repo_k in (seal.get("reviewed_rel_hashes_by_repo") or {}).keys():
            res_c = _main_repo_from_common_dir(str(repo_k), timeout=timeout)
            if res_c:
                return res_c
    for wt_k, wt_v in (state.get("tracked_worktrees") or {}).items():
        res = _resolve_main_repo_root(str(wt_k), timeout=timeout)
        if res:
            return res
        res_c = _main_repo_from_common_dir(str((wt_v or {}).get("common_dir") or ""), timeout=timeout)
        if res_c:
            return res_c
    repo_cache: dict[str, str] = {}
    edit_candidates = (
        list((state.get("tool_edits") or {}).keys())
        + list((scan or {}).get("edit_paths") or [])
        + list((scan or {}).get("all_edit_paths") or [])
    )
    for p in edit_candidates:
        abs_p = _resolve_abs(str(p), cwd)
        if not abs_p:
            continue
        f_repo = _git_root_for_file(abs_p, repo_cache, timeout=timeout)
        if f_repo:
            res = _resolve_main_repo_root(f_repo, timeout=timeout)
            if res:
                return res
    for ev_wt in (scan or {}).get("worktree_add_events") or []:
        if isinstance(ev_wt, (list, tuple)) and len(ev_wt) >= 3 and ev_wt[2]:
            abs_wt = _resolve_abs(str(ev_wt[2]), cwd)
            if not abs_wt:
                continue
            res = _resolve_main_repo_root(abs_wt, timeout=timeout)
            if res:
                return res
            f_repo = _git_root_for_file(abs_wt, repo_cache, timeout=timeout)
            if f_repo:
                res = _resolve_main_repo_root(f_repo, timeout=timeout)
                if res:
                    return res
    return ""


def _has_worktree_skip_token(text: str) -> bool:
    if not text:
        return False
    low = text.lower()
    return "#noworktree" in low or "[skip-worktree]" in low


def _has_gh_skip_token(text: str) -> bool:
    if not text:
        return False
    low = text.lower()
    return "#nogh" in low or "[skip-gh]" in low


def _has_build_skip_token(text: str) -> bool:
    if not text:
        return False
    low = text.lower()
    return "#nobuild" in low or "[skip-build]" in low


def _user_mandated_local_build(last_user_input: str, latest_user_text: str) -> bool:
    combined = f"{last_user_input or ''} {latest_user_text or ''}".lower()
    if any(
        tok in combined
        for tok in (
            "#localbuild",
            "[allow-local-build]",
            "build locally",
            "compile locally",
            "local build",
            "manual build",
            "manually build",
            "build manually",
            "compile manually",
            "run dotnet build",
            "run dotnet test",
            "run msbuild",
            "run cmake",
        )
    ):
        return True
    return False


def _user_mandated_review(user_text: str) -> bool:
    low = (user_text or "").lower()
    return any(
        tok in low
        for tok in (
            "#review",
            "[require-review]",
            "adversarial review",
            "run review",
            "full review",
        )
    )


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    pat = _norm_posix(pattern).lstrip("/")
    out: list[str] = ["^"]
    i = 0
    n = len(pat)
    while i < n:
        if pat.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
            continue
        if pat[i : i + 3] == "/**" and i + 3 == n:
            out.append("(?:/.*)?")
            i += 3
            continue
        if pat.startswith("**", i):
            out.append(".*")
            i += 2
            continue
        ch = pat[i]
        if ch == "*":
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(ch))
        i += 1
    out.append("$")
    return re.compile("".join(out), re.IGNORECASE)


def _path_matches_glob(rel_posix: str, pattern: str) -> bool:
    """Match a repo-relative POSIX path against a glob pattern (`**/`, `/**`, `*`, `?`, or basename)."""
    if not rel_posix or not pattern:
        return False
    norm_path = _norm_posix(rel_posix).lstrip("/")
    norm_pat = _norm_posix(pattern).lstrip("/")
    if not norm_path or not norm_pat:
        return False
    target = os.path.basename(norm_path) if "/" not in norm_pat else norm_path
    try:
        return bool(_glob_to_regex(norm_pat).match(target))
    except re.error:
        return False


def _is_synthetic_marker_key(file_key: str) -> bool:
    return (
        file_key == "__git_verification_failed__"
        or file_key.endswith("/__git_verification_failed__")
        or file_key.endswith("/__worktree_removed_before_pass__")
    )


def _collect_known_worktree_roots(state: dict[str, Any], repo_root: str = "") -> list[str]:
    roots: list[str] = []
    seen: set[str] = set()

    def _add(p: str) -> None:
        if not p:
            return
        abs_p = _resolve_abs(p)
        cmp_p = _norm_compare(abs_p)
        if cmp_p and cmp_p not in seen:
            seen.add(cmp_p)
            roots.append(abs_p)

    for wt_k, wt_v in (state.get("tracked_worktrees") or {}).items():
        _add(str((wt_v or {}).get("repo_root") or wt_k))
    seal = state.get("pass_seal") if isinstance(state.get("pass_seal"), dict) else None
    if seal:
        for wt_k, wt_v in (seal.get("worktree_seals") or {}).items():
            _add(str((wt_v or {}).get("repo_root") or wt_k))
        _add(str((seal.get("main_repo") or {}).get("repo_root") or ""))
    _add(str((state.get("baseline") or {}).get("repo_root") or ""))
    _add(repo_root)
    roots.sort(key=len, reverse=True)
    return roots


def _repo_rel_for_scope(
    file_key: str,
    repo_root: str = "",
    worktree_roots: list[str] | None = None,
    repo_cache: dict[str, str] | None = None,
) -> str:
    """Normalize a code_files entry (relative or worktree-prefixed absolute) to its repo-relative POSIX path."""
    if not file_key:
        return ""
    norm = _norm_posix(file_key)
    is_abs = os.path.isabs(file_key) or bool(re.match(r"^[A-Za-z]:/", norm))
    if not is_abs:
        return norm.lstrip("/")
    abs_k = _resolve_abs(file_key)
    candidates: list[str] = []
    if worktree_roots:
        for r in worktree_roots:
            if r:
                candidates.append(_resolve_abs(r))
    if repo_root:
        candidates.append(_resolve_abs(repo_root))
    candidates.sort(key=len, reverse=True)
    for root in candidates:
        if root and _path_is_inside_dir(abs_k, root):
            try:
                rel = _norm_posix(os.path.relpath(abs_k, root))
                if not rel.startswith("../") and rel != "..":
                    return rel.lstrip("/")
            except ValueError:
                pass
    cache = repo_cache if repo_cache is not None else {}
    f_repo = _git_root_for_file(abs_k, cache, timeout=2.0)
    if f_repo and _path_is_inside_dir(abs_k, f_repo):
        try:
            rel = _norm_posix(os.path.relpath(abs_k, f_repo))
            if not rel.startswith("../") and rel != "..":
                return rel.lstrip("/")
        except ValueError:
            pass
    return norm.lstrip("/")


def _match_scopes_for_files(
    files: list[str],
    settings: dict[str, Any],
    repo_root: str = "",
    worktree_roots: list[str] | None = None,
) -> tuple[list[tuple[dict[str, Any], list[str]]], list[str]]:
    """Return ([(scope_dict, matched_files)], unmatched_files) preserving scope order."""
    scopes: list[dict[str, Any]] = [s for s in (settings.get("scopes") or []) if isinstance(s, dict)]
    if not scopes or not files:
        return [], list(files)
    matched_by_idx: dict[int, list[str]] = {}
    unmatched: list[str] = []
    repo_cache: dict[str, str] = {}
    for fk in files:
        if _is_synthetic_marker_key(fk):
            unmatched.append(fk)
            continue
        rel = _repo_rel_for_scope(fk, repo_root=repo_root, worktree_roots=worktree_roots, repo_cache=repo_cache)
        hit_any = False
        for idx, sc in enumerate(scopes):
            if any(_path_matches_glob(rel, pat) for pat in (sc.get("paths") or [])):
                matched_by_idx.setdefault(idx, []).append(fk)
                hit_any = True
        if not hit_any:
            unmatched.append(fk)
    matched_list = [(scopes[idx], matched_by_idx[idx]) for idx in sorted(matched_by_idx.keys())]
    return matched_list, unmatched


def _resolve_single_source_policy(
    level: str,
    base_wf: dict[str, Any],
    explicit_wf_keys: set[str],
    req_rev_val: bool,
    explicit_req_rev: bool,
    user_text: str,
    force_strict: bool,
    force_review: bool,
) -> tuple[str, bool, dict[str, Any]]:
    eff_level = "strict" if force_strict else _normalize_level(level, "strict")
    low = (user_text or "").lower()
    mandated_rev = force_review or _user_mandated_review(user_text)
    mandated_wt = "#worktree" in low or "[require-worktree]" in low
    mandated_gh = "#gh" in low or "[require-gh]" in low

    wf = dict(base_wf)
    if eff_level == "strict":
        eff_req_rev = True if force_review else bool(req_rev_val)
        return eff_level, eff_req_rev, wf

    if eff_level == "user_mandated":
        if explicit_req_rev:
            eff_req_rev = bool(req_rev_val) or mandated_rev
        else:
            eff_req_rev = mandated_rev
        for k in GATED_WORKFLOW_KEYS:
            mandated_k = mandated_wt if k == "require_worktree" else mandated_gh
            if k in explicit_wf_keys:
                wf[k] = bool(wf.get(k, False)) or mandated_k
            else:
                wf[k] = mandated_k
        return eff_level, eff_req_rev, wf

    # eff_level == "free"
    eff_req_rev = True if force_review else (bool(req_rev_val) if explicit_req_rev else False)
    for k in GATED_WORKFLOW_KEYS:
        if k in explicit_wf_keys:
            wf[k] = bool(wf.get(k, False))
        else:
            wf[k] = False
    return eff_level, eff_req_rev, wf


def _resolve_effective_policy_for_files(
    settings: dict[str, Any],
    files: list[str],
    repo_root: str = "",
    user_text: str = "",
    worktree_roots: list[str] | None = None,
) -> dict[str, Any]:
    """Resolve effective allowance level, require_review, workflow, and matched scopes for `files`.

    When files span multiple scopes, the MOST RESTRICTIVE policy wins (`strict > user_mandated > free`).
    """
    low = (user_text or "").lower()
    force_strict = "#strict" in low or "[strict]" in low
    force_review = "#review" in low or "[require-review]" in low

    base_level = _normalize_level(settings.get("level"), "strict")
    base_wf = dict(DEFAULT_WORKFLOW_SETTINGS)
    if isinstance(settings.get("workflow"), dict):
        base_wf.update(settings["workflow"])
    base_explicit_wf = {str(k) for k in (settings.get("_explicit_workflow_keys") or []) if isinstance(k, str)}
    base_req_rev = bool(settings.get("require_review", True))
    base_explicit_req_rev = bool(settings.get("_explicit_require_review", False))

    matched_scopes, unmatched_files = _match_scopes_for_files(
        files, settings, repo_root=repo_root, worktree_roots=worktree_roots
    )

    sources: list[tuple[str, bool, dict[str, Any]]] = []
    merged_non_gated_wf = dict(base_wf)

    for sc, _sc_files in matched_scopes:
        sc_level = sc.get("level") or base_level
        sc_wf_ov = sc.get("workflow") if isinstance(sc.get("workflow"), dict) else {}
        sc_wf = dict(base_wf)
        sc_wf.update(sc_wf_ov)
        merged_non_gated_wf.update(sc_wf_ov)
        sc_explicit_wf = set(sc_wf_ov.keys())
        if not sc.get("level"):
            sc_explicit_wf |= base_explicit_wf
        if sc.get("require_review") is not None:
            sc_req_rev = bool(sc["require_review"])
            sc_explicit_req = True
        else:
            sc_req_rev = base_req_rev
            sc_explicit_req = base_explicit_req_rev if not sc.get("level") else False
        sources.append(
            _resolve_single_source_policy(
                sc_level,
                sc_wf,
                sc_explicit_wf,
                sc_req_rev,
                sc_explicit_req,
                user_text,
                force_strict,
                force_review,
            )
        )

    if unmatched_files or not matched_scopes:
        sources.append(
            _resolve_single_source_policy(
                base_level,
                base_wf,
                base_explicit_wf,
                base_req_rev,
                base_explicit_req_rev,
                user_text,
                force_strict,
                force_review,
            )
        )

    eff_level = max((s[0] for s in sources), key=lambda lv: LEVEL_RANK.get(lv, 2))
    eff_req_rev = any(s[1] for s in sources)
    eff_wf = dict(merged_non_gated_wf)
    for k in GATED_WORKFLOW_KEYS:
        eff_wf[k] = any(bool(s[2].get(k, False)) for s in sources)

    eff_settings = dict(settings)
    eff_settings["level"] = eff_level
    eff_settings["require_review"] = eff_req_rev
    eff_settings["workflow"] = eff_wf

    return {
        "level": eff_level,
        "require_review": eff_req_rev,
        "workflow": eff_wf,
        "settings": eff_settings,
        "matched_scopes": matched_scopes,
        "unmatched_files": unmatched_files,
    }


def _sealed_reviewed_files(seal: dict[str, Any] | None) -> list[str]:
    if not isinstance(seal, dict):
        return []
    out: list[str] = []
    for rel_map in (seal.get("reviewed_rel_hashes_by_repo") or {}).values():
        if isinstance(rel_map, dict):
            out.extend(str(k) for k in rel_map.keys())
    for abs_p in (seal.get("non_git_hashes") or {}).keys():
        out.append(str(abs_p))
    return sorted(set(out))


def _norm_cmd_head(tok: str) -> str:
    h = os.path.basename(tok).lower()
    for ext in (".exe", ".cmd", ".bat", ".ps1"):
        if h.endswith(ext):
            h = h[: -len(ext)]
            break
    return h


def _extract_executable_segments(cmd_line: str, _depth: int = 0) -> list[tuple[str, list[str]]]:
    """Extract normalized executable command segments `(seg_text, tokens)` from shell commands."""
    if not cmd_line or _depth > 3:
        return []
    out: list[tuple[str, list[str]]] = []
    for seg in _split_shell_segments_with_groups(cmd_line):
        if seg in ("(", ")", "$(", "`(", "`)"):
            continue
        try:
            tokens = _split_shell_tokens(seg)
        except ValueError:
            tokens = seg.split()
        if not tokens:
            continue
        while tokens:
            if len(tokens) >= 3 and tokens[0].startswith("$") and tokens[1] == "=":
                tokens = tokens[2:]
                continue
            if len(tokens) >= 2 and _PS_VAR_ASSIGN_RE.match(tokens[0]):
                tokens = tokens[1:]
                continue
            break
        tokens, _ = _strip_command_prefixes(tokens, "")
        if not tokens:
            continue
        head_noext = _norm_cmd_head(tokens[0])
        inner = _unwrap_shell_wrapper_script(head_noext, tokens)
        if inner:
            out.extend(_extract_executable_segments(inner, _depth=_depth + 1))
            continue
        out.append((" ".join(tokens), tokens))
    return out


def _segment_matches_command_rule(tokens: list[str], rule: str) -> bool:
    """Match an executable command token list against a rule like `msbuild`, `dotnet build`, or `cmake --build`."""
    if not tokens or not rule or not rule.strip():
        return False
    r_toks = rule.strip().lower().split()
    if not r_toks:
        return False
    head_norm = _norm_cmd_head(tokens[0])
    r0 = _norm_cmd_head(r_toks[0])
    if head_norm != r0 and tokens[0].lower() != r_toks[0]:
        return False
    if len(r_toks) == 1:
        return True
    rest_low = [t.lower() for t in tokens[1:]]
    if not rest_low:
        return False
    # Flag-based subcommand rule (e.g. `cmake --build`, `devenv /build`): match flags in order anywhere in args.
    if r_toks[1].startswith(("-", "/")):
        pos = 0
        for rt in r_toks[1:]:
            found = False
            while pos < len(rest_low):
                cur = rest_low[pos]
                pos += 1
                if cur == rt or (rt.startswith("--") and cur.startswith(rt + "=")):
                    found = True
                    break
            if not found:
                return False
        return True
    # Subcommand rule (e.g. `dotnet build`, `npm run build`): skip leading global flags
    # (including value-taking global flags like `npm --prefix app run build`), while
    # stopping at the first real subcommand so `dotnet test --filter build` never matches `dotnet build`.
    need = r_toks[1:]
    idx = 0
    while idx < len(rest_low) and rest_low[idx].startswith("-"):
        tok = rest_low[idx]
        if (
            "=" not in tok
            and ":" not in tok
            and idx + 1 < len(rest_low)
            and not rest_low[idx + 1].startswith("-")
            and rest_low[idx + 1 : idx + 1 + len(need)] != need
        ):
            idx += 2
        else:
            idx += 1
    return rest_low[idx : idx + len(need)] == need


def _segment_matches_pattern_rule(seg_text: str, pattern: str) -> bool:
    if not seg_text or not pattern:
        return False
    try:
        return bool(re.search(pattern, seg_text, re.IGNORECASE))
    except re.error:
        return False


def _infer_repo_from_command(cmd_line: str, cwd: str, timeout: float = 2.0) -> str:
    """Best-effort repo root inference from directory/file arguments inside a shell command."""
    repo_cache: dict[str, str] = {}
    for _seg_text, tokens in _extract_executable_segments(cmd_line):
        for idx, tok in enumerate(tokens):
            if not tok or tok.startswith("-"):
                continue
            cand = tok.split("=", 1)[1] if ("=" in tok and (":" in tok or "/" in tok or "\\" in tok)) else tok
            has_sep = any(ch in cand for ch in ("/", "\\", ":"))
            if not has_sep:
                # Allow single-segment relative directory tokens (e.g. `git -C child_repo ...`, `cd child_repo`)
                # as long as it's an argument (not the command head) and resolves to an existing directory.
                if idx == 0 or not cwd:
                    continue
                abs_p = _resolve_abs(cand, cwd)
                if not abs_p or not os.path.isdir(abs_p):
                    continue
                res = _resolve_main_repo_root(abs_p, timeout=timeout)
                if res:
                    return res
                continue
            abs_p = _resolve_abs(cand, cwd)
            if not abs_p:
                continue
            if os.path.isdir(abs_p):
                res = _resolve_main_repo_root(abs_p, timeout=timeout)
                if res:
                    return res
            elif os.path.exists(os.path.dirname(abs_p)):
                f_repo = _git_root_for_file(abs_p, repo_cache, timeout=timeout)
                if f_repo:
                    res = _resolve_main_repo_root(f_repo, timeout=timeout)
                    if res:
                        return res
    return ""


def _collect_all_build_policies(settings: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    top_build = _normalize_build_policy(settings.get("build"))
    policies: list[tuple[str, dict[str, Any]]] = [("default", top_build)]
    for sc in settings.get("scopes") or []:
        if not isinstance(sc, dict):
            continue
        sc_build_ov = sc.get("build") if isinstance(sc.get("build"), dict) else {}
        if sc_build_ov:
            policies.append((str(sc.get("name") or "scope"), _normalize_build_policy(sc_build_ov, top_build)))
    return policies


def _evaluate_pretool_run_command(
    cmd_line: str,
    eff_settings: dict[str, Any],
    last_user_input: str,
    latest_user_text: str,
) -> dict[str, Any]:
    """Enforce per-scope `build.mode` (`strict` / `user_mandated` / `free`) on `run_command`."""
    if not cmd_line or not cmd_line.strip():
        return {"decision": "allow"}
    policies = _collect_all_build_policies(eff_settings)
    blocking_policies = [
        (name, pol)
        for name, pol in policies
        if pol["mode"] in ("strict", "user_mandated")
        and (pol["blocked_local_commands"] or pol["blocked_local_patterns"])
    ]
    if not blocking_policies:
        return {"decision": "allow"}

    if (
        _has_skip_token(last_user_input, eff_settings)
        or _has_skip_token(latest_user_text, eff_settings)
        or _has_build_skip_token(last_user_input)
        or _has_build_skip_token(latest_user_text)
    ):
        return {"decision": "allow"}

    user_mandated_local = _user_mandated_local_build(last_user_input, latest_user_text)
    explicitly_blocked_heads: set[str] = set()
    for _name, pol in blocking_policies:
        for rule in pol["blocked_local_commands"]:
            r0 = rule.strip().split()[0] if rule.strip() else ""
            if r0:
                explicitly_blocked_heads.add(_norm_cmd_head(r0))

    permitting_policies = [
        (name, pol)
        for name, pol in policies
        if (pol["mode"] == "free" or (pol["mode"] == "user_mandated" and user_mandated_local))
        and (pol["allowed_local_commands"] or pol["allowed_local_patterns"])
    ]

    skip_heads = _READONLY_CMDS | {"git", "gh"}
    for seg_text, tokens in _extract_executable_segments(cmd_line):
        if not tokens:
            continue
        head_norm = _norm_cmd_head(tokens[0])
        if head_norm in skip_heads and head_norm not in explicitly_blocked_heads:
            continue

        # Explicit allow rules from any permitted scope carve out from broad blocks (e.g. `msbuild.*\.csproj`).
        explicitly_allowed = False
        for _a_name, a_pol in permitting_policies:
            if any(_segment_matches_command_rule(tokens, r) for r in a_pol["allowed_local_commands"]):
                explicitly_allowed = True
                break
            if any(_segment_matches_pattern_rule(seg_text, p) for p in a_pol["allowed_local_patterns"]):
                explicitly_allowed = True
                break
        if explicitly_allowed:
            continue

        for b_name, b_pol in blocking_policies:
            if b_pol["mode"] == "user_mandated" and user_mandated_local:
                continue
            matched_rule = ""
            for r in b_pol["blocked_local_commands"]:
                if _segment_matches_command_rule(tokens, r):
                    matched_rule = r
                    break
            if not matched_rule:
                for p in b_pol["blocked_local_patterns"]:
                    if _segment_matches_pattern_rule(seg_text, p):
                        matched_rule = f"/{p}/"
                        break
            if matched_rule:
                parts = [
                    f"[AGY-FORGE BUILD GUARD] Local build command `{seg_text[:120]}` is blocked by scope `{b_name}` "
                    f"(`build.mode: \"{b_pol['mode']}\"`, matched `{matched_rule}`)."
                ]
                if b_pol["mcp_tools"]:
                    parts.append("Required build MCP tool(s): " + ", ".join(f"`{t}`" for t in b_pol["mcp_tools"]) + ".")
                if b_pol["instructions"]:
                    parts.append(f"Build instructions: {b_pol['instructions']}")
                if b_pol["mode"] == "user_mandated":
                    parts.append("To run this build locally, the user must explicitly authorize it (e.g. `#localbuild` or `build locally`).")
                parts.append("(Or opt out of build checks with `#nobuild`.)")
                return {"decision": "deny", "reason": "\n".join(parts)}

    return {"decision": "allow"}


_BUILTIN_NON_MCP_TOOLS = {
    "read_file",
    "write_file",
    "edit_file",
    "run_command",
    "invoke_subagent",
    "define_subagent",
    "manage_subagents",
    "send_message",
    "manage_task",
    "schedule",
    "update_steps",
    "ask_question",
    "search_web",
    "run_workflow",
    "swarm",
    "list_resources",
    "read_resource",
}

_MCP_FAILED_STATUSES = {
    "failed",
    "error",
    "compile_error",
    "build_failed",
    "timed_out",
    "timeout",
    "cancelled",
    "canceled",
    "rejected",
}


def _has_blocking_build_policies(eff_settings: dict[str, Any]) -> bool:
    for _name, pol in _collect_all_build_policies(eff_settings):
        if pol["mode"] in ("strict", "user_mandated") and (
            pol["blocked_local_commands"] or pol["blocked_local_patterns"]
        ):
            return True
    return False


def _json_obj_indicates_failure(obj: Any, _depth: int = 0) -> bool:
    if _depth > 6:
        return False
    if isinstance(obj, dict):
        if (
            obj.get("ok") is False
            or obj.get("success") is False
            or obj.get("passed") is False
            or obj.get("compiled") is False
            or obj.get("isError") is True
        ):
            return True
        st = str(obj.get("status") or "").strip().lower()
        if st in _MCP_FAILED_STATUSES:
            return True
        for ek in ("exitCode", "exit_code", "returnCode", "return_code"):
            ev = obj.get(ek)
            if isinstance(ev, int) and not isinstance(ev, bool) and ev != 0:
                return True
        err_v = obj.get("error")
        if err_v is True or (isinstance(err_v, str) and err_v.strip()) or (isinstance(err_v, dict) and bool(err_v)):
            return True
        errs_v = obj.get("errors")
        if isinstance(errs_v, list) and len(errs_v) > 0:
            return True
        for val in obj.values():
            if isinstance(val, (dict, list)) and _json_obj_indicates_failure(val, _depth + 1):
                return True
        return False
    if isinstance(obj, list):
        return any(
            isinstance(item, (dict, list)) and _json_obj_indicates_failure(item, _depth + 1)
            for item in obj
        )
    return False


def _mcp_tool_failed(content: str) -> bool:
    """Return True if an MCP tool GENERIC result indicates an error or failed build/compile."""
    if not content:
        return False
    low = content.lower()
    head = low[:300]
    if any(
        err in head
        for err in ("tool execution failed", "error calling mcp tool", "mcp error", "exception:")
    ):
        return True
    stripped = content.strip()
    candidates: list[str] = []
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)
    else:
        brace_s = stripped.find("{")
        brace_e = stripped.rfind("}")
        if brace_s >= 0 and brace_e > brace_s:
            candidates.append(stripped[brace_s : brace_e + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, (dict, list)):
            return _json_obj_indicates_failure(obj)
    if re.search(r'"(?:ok|success|passed|compiled)"\s*:\s*false\b', content, re.IGNORECASE):
        return True
    if re.search(r'"isError"\s*:\s*true\b', content, re.IGNORECASE):
        return True
    if re.search(
        r'"status"\s*:\s*"(?:failed|error|compile_error|build_failed|timed_out|timeout|cancelled|canceled|rejected)"',
        content,
        re.IGNORECASE,
    ):
        return True
    if re.search(r'"exit_?[cC]ode"\s*:\s*(?!0\b)-?\d+', content):
        return True
    return False


def _mcp_call_matches_rule(call: dict[str, Any], rule: str) -> bool:
    r = (rule or "").strip().lower()
    if not r:
        return False
    server = str(call.get("server") or "").strip().lower()
    tool = str(call.get("tool") or "").strip().lower()
    if not tool:
        return False
    if ":" in r:
        r_srv, r_tool = r.split(":", 1)
        return server == r_srv.strip() and tool == r_tool.strip()
    if "/" in r:
        r_srv, r_tool = r.split("/", 1)
        return server == r_srv.strip() and tool == r_tool.strip()
    return bool(tool == r or (server and f"mcp__{server}__{tool}" == r))


def _evaluate_build_check_gate(
    state: dict[str, Any],
    scan: dict[str, Any],
    policy: dict[str, Any],
    settings: dict[str, Any],
    last_edit_step: int,
    last_user_input: str,
    latest_user_text: str,
    *,
    sealed_check: bool = False,
) -> str | None:
    """Verify a passing compile/build ran after the latest code edit for every scope with `build.required: true`."""
    if _has_build_skip_token(last_user_input) or _has_build_skip_token(latest_user_text):
        return None

    top_build = _normalize_build_policy(settings.get("build"))
    required_checks: list[tuple[str, dict[str, Any], list[str]]] = []

    for sc, sc_files in policy.get("matched_scopes") or []:
        eff_b = _normalize_build_policy(sc.get("build"), top_build)
        if eff_b["required"]:
            required_checks.append((str(sc.get("name") or "scope"), eff_b, list(sc_files)))

    unmatched = policy.get("unmatched_files") or []
    if (unmatched or not (policy.get("matched_scopes") or [])) and top_build["required"]:
        required_checks.append(("default", top_build, list(unmatched)))

    if not required_checks:
        return None

    turn_start = int(state.get("turn_start_step", 0))
    seal = _get_valid_pass_seal(state, scan)
    seal_reply = int(seal["reply_step"]) if seal else -1
    # When checking already-sealed reviewed files (PR4 HIGH-2), accept builds that ran after
    # `last_edit_step` (even before the reviewer replied PASS). For unsealed post-PASS changes,
    # require a fresh build after both `last_edit_step` and the prior `seal_reply`.
    strict_after = last_edit_step if sealed_check else max(last_edit_step, seal_reply)

    def _is_after_edit(step_num: int) -> bool:
        if strict_after >= 0:
            return step_num > strict_after
        return step_num >= turn_start

    user_mandated_local = _user_mandated_local_build(last_user_input, latest_user_text)
    verified_mcp = [
        c for c in (scan.get("verified_mcp_calls") or []) if _is_after_edit(int(c.get("planner_step", -1)))
    ]
    verified_cmds = [
        c for c in (scan.get("verified_commands") or []) if _is_after_edit(int(c.get("planner_step", -1)))
    ]

    missing_blocks: list[str] = []
    for scope_name, b_pol, sc_files in required_checks:
        mode = b_pol["mode"]
        mcp_rules = b_pol["mcp_tools"]
        req_cmds = b_pol["required_commands"]
        local_cmds = list(b_pol["allowed_local_commands"])
        local_pats = list(b_pol["allowed_local_patterns"])
        if mode == "user_mandated" and user_mandated_local:
            local_cmds.extend(b_pol["blocked_local_commands"])
            local_pats.extend(b_pol["blocked_local_patterns"])
        can_use_local = (mode == "free") or (mode == "user_mandated" and user_mandated_local)

        satisfied = False
        if mcp_rules and any(
            _mcp_call_matches_rule(call, rule) for call in verified_mcp for rule in mcp_rules
        ):
            satisfied = True

        if not satisfied and (req_cmds or (can_use_local and (local_cmds or local_pats))):
            for vc in verified_cmds:
                for seg_text, tokens in _extract_executable_segments(str(vc.get("cmd") or "")):
                    if req_cmds and any(_segment_matches_command_rule(tokens, r) for r in req_cmds):
                        satisfied = True
                        break
                    if can_use_local:
                        if any(_segment_matches_command_rule(tokens, r) for r in local_cmds):
                            satisfied = True
                            break
                        if any(_segment_matches_pattern_rule(seg_text, p) for p in local_pats):
                            satisfied = True
                            break
                if satisfied:
                    break

        if not satisfied:
            shown = ", ".join(sc_files[:8])
            if len(sc_files) > 8:
                shown += f", ... (+{len(sc_files) - 8} more)"
            accepted: list[str] = []
            if mcp_rules:
                accepted.append("MCP tool(s): " + ", ".join(f"`{t}`" for t in mcp_rules))
            if req_cmds:
                accepted.append("command(s): " + ", ".join(f"`{c}`" for c in req_cmds))
            if can_use_local and (local_cmds or local_pats):
                local_list = [f"`{c}`" for c in local_cmds] + [f"`/{p}/`" for p in local_pats]
                accepted.append("local build command(s): " + ", ".join(local_list))
            block_lines = [
                f"- Scope `{scope_name}` (`build.mode: \"{mode}\"`, `build.required: true`)",
                f"  Modified files ({len(sc_files)}): {shown or '(changed files)'}",
            ]
            if accepted:
                block_lines.append("  Accepted verification: " + " OR ".join(accepted))
            if b_pol["instructions"]:
                block_lines.append(f"  Instructions: {b_pol['instructions']}")
            missing_blocks.append("\n".join(block_lines))

    if not missing_blocks:
        return None

    return (
        "[AGY-FORGE BUILD CHECK GATE — STOP BLOCKED]\n"
        "Modified code files require a passing build/compile verification AFTER your latest code edit before stopping:\n"
        + "\n".join(missing_blocks)
        + "\n\nRun the required build/compile verification above, fix any compilation errors, and try again (or opt out with `#nobuild`)."
    )


def _parse_github_slug_from_url(url: str) -> str:
    """Extract lowercase `owner/repo` from a GitHub remote URL, or '' for non-GitHub URLs."""
    u = (url or "").strip()
    if not u:
        return ""
    m = re.match(
        r"^(?:https?://(?:[^@/\s]+@)?|ssh://(?:[^@/\s]+@)?|git@)github\.com[:/]([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$",
        u,
        re.IGNORECASE,
    )
    return m.group(1).lower() if m else ""


def _get_github_repo_slug(repo_root: str, remote_name: str = "origin", timeout: float = 2.0) -> str:
    if not repo_root or not os.path.isdir(repo_root):
        return ""
    rc, out = _run_git(repo_root, ["remote", "get-url", remote_name or "origin"], timeout=timeout)
    if rc != 0:
        return ""
    return _parse_github_slug_from_url(out.decode("utf-8", "replace").strip())


def _extract_gh_command_info(cmd_line: str) -> dict[str, Any] | None:
    """Inspect a run_command string for real `gh` CLI subcommands (never fooled by `echo`)."""
    if not cmd_line or "gh" not in cmd_line.lower():
        return None
    actions: list[str] = []
    issue_labels: list[str] = []
    issue_create_calls: list[list[str]] = []
    issue_list_calls: list[list[str]] = []
    pr_draft = False
    for seg in _split_shell_segments_with_groups(cmd_line):
        if seg in ("(", ")", "$(", "`(", "`)"):
            continue
        try:
            tokens = _split_shell_tokens(seg)
        except ValueError:
            tokens = seg.split()
        if not tokens:
            continue
        # Strip PowerShell variable capture (`$url = gh ...` or `$url= gh ...`; PR2 LOW-1).
        while tokens:
            if len(tokens) >= 3 and tokens[0].startswith("$") and tokens[1] == "=":
                tokens = tokens[2:]
                continue
            if len(tokens) >= 2 and _PS_VAR_ASSIGN_RE.match(tokens[0]):
                tokens = tokens[1:]
                continue
            break
        tokens, _ = _strip_command_prefixes(tokens, "")
        if not tokens:
            continue
        head_tok = os.path.basename(tokens[0]).lower()
        head_noext = head_tok[:-4] if head_tok.endswith(".exe") else head_tok
        inner = _unwrap_shell_wrapper_script(head_noext, tokens)
        if inner:
            sub_info = _extract_gh_command_info(inner)
            if sub_info:
                actions.extend(sub_info["actions"])
                issue_labels.extend(sub_info.get("issue_labels") or [])
                issue_create_calls.extend(sub_info.get("issue_create_calls") or [])
                issue_list_calls.extend(sub_info.get("issue_list_calls") or [])
                pr_draft = pr_draft or bool(sub_info["pr_draft"])
            continue
        if head_noext != "gh" or len(tokens) < 2:
            continue
        sub1 = tokens[1].lower()
        sub2 = tokens[2].lower() if len(tokens) >= 3 and not tokens[2].startswith("-") else ""
        if sub1 in ("issue", "pr") and sub2:
            act = f"{sub1}:{sub2}"
            actions.append(act)
            rest = tokens[3:]
            if act == "pr:create":
                if any(a.lower() == "--draft" or a == "-d" for a in rest):
                    pr_draft = True
            elif act in ("issue:create", "issue:list"):
                call_labels: list[str] = []
                k = 0
                while k < len(rest):
                    tok = rest[k]
                    low_tok = tok.lower()
                    if low_tok in ("-l", "--label") and k + 1 < len(rest):
                        for part in rest[k + 1].split(","):
                            if part.strip():
                                lb = part.strip().lower()
                                issue_labels.append(lb)
                                call_labels.append(lb)
                        k += 2
                        continue
                    if low_tok.startswith(("--label=", "-l=")):
                        for part in tok.split("=", 1)[1].split(","):
                            if part.strip():
                                lb = part.strip().lower()
                                issue_labels.append(lb)
                                call_labels.append(lb)
                    k += 1
                if act == "issue:create":
                    issue_create_calls.append(call_labels)
                else:
                    issue_list_calls.append(call_labels)
        elif sub1 == "api":
            actions.append("api")
    if not actions:
        return None
    return {
        "actions": actions,
        "pr_draft": pr_draft,
        "issue_labels": issue_labels,
        "issue_create_calls": issue_create_calls,
        "issue_list_calls": issue_list_calls,
    }


def _query_gh_pr_for_branch(
    repo_root: str,
    branch_name: str,
    gh_slug: str,
    timeout: float = 5.0,
) -> dict[str, Any] | None:
    """Optional read-only live `gh pr list` fallback when resuming an existing PR branch."""
    if not repo_root or not branch_name or not gh_slug:
        return None
    try:
        p = subprocess.run(
            [
                "gh",
                "pr",
                "list",
                "-R",
                gh_slug,
                "--head",
                branch_name,
                "--state",
                "all",
                "--limit",
                "5",
                "--json",
                "number,url,state,isDraft,body",
            ],
            cwd=repo_root,
            capture_output=True,
            timeout=timeout,
        )
    except Exception:
        return None
    if p.returncode != 0:
        return None
    try:
        prs = json.loads(p.stdout.decode("utf-8", "replace"))
    except Exception:
        return None
    if not isinstance(prs, list):
        return None
    for pr in prs:
        if not isinstance(pr, dict):
            continue
        url = str(pr.get("url") or "")
        m = GH_PR_URL_RE.search(url)
        if m and m.group(1).lower() == gh_slug:
            return pr
    return None


def _norm_posix(path_str: str) -> str:
    p = path_str.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def _resolve_abs(path_str: str, cwd: str = "") -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if not p.is_absolute() and cwd:
        p = Path(cwd) / p
    try:
        resolved = str(p.resolve())
    except OSError:
        resolved = os.path.abspath(str(p))
    return _norm_posix(resolved)


def _norm_compare(path_str: str, cwd: str = "") -> str:
    resolved = _resolve_abs(path_str, cwd) if path_str else ""
    return resolved.lower() if os.name == "nt" else resolved


def _unquote_arg(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        return str(value)
    s = value.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            decoded = json.loads(s)
            if isinstance(decoded, str):
                return decoded
        except Exception:
            pass
    return s


def _is_gate_state_path(path_str: str, cwd: str = "") -> bool:
    if not path_str:
        return False
    cmp_path = _norm_compare(path_str, cwd)
    base = os.path.basename(cmp_path)
    if base.startswith(".adversarial_review_state_"):
        return True
    state_dir_cmp = _norm_compare(str(STATE_DIR)).rstrip("/") + "/"
    return cmp_path.startswith(state_dir_cmp)


def is_ignored_path(
    path_str: str,
    settings: dict[str, Any],
    artifact_dir: str = "",
    base_dir: str = "",
) -> bool:
    if not path_str:
        return True
    norm = _norm_posix(path_str)
    low = norm.lower()

    if artifact_dir:
        art_cmp = _norm_compare(artifact_dir).rstrip("/") + "/"
        if os.path.isabs(path_str) and _norm_compare(path_str).startswith(art_cmp):
            return True

    if _is_gate_state_path(path_str, base_dir):
        return True
    if _is_repo_config_path(path_str, base_dir):
        return True

    # Always ignore Antigravity internal brain / system_generated files.
    if "/.system_generated/" in low or low.startswith(".system_generated/"):
        return True
    if "/.gemini/antigravity" in low and "/brain/" in low:
        return True

    # For absolute paths, strip base_dir before checking ignore_path_prefixes so
    # unrelated ancestor folders on disk cannot cause false ignores.
    rel_check = low
    if os.path.isabs(path_str):
        if base_dir:
            base_cmp = _norm_compare(base_dir).rstrip("/") + "/"
            p_cmp = _norm_compare(path_str)
            if p_cmp.startswith(base_cmp):
                rel_check = p_cmp[len(base_cmp):].lower()
            else:
                rel_check = os.path.basename(p_cmp).lower()
        else:
            rel_check = os.path.basename(low)

    prefixes = [
        _norm_posix(p).lower().rstrip("/") + "/"
        for p in settings.get("ignore_path_prefixes", [])
        if p
    ]
    parts = rel_check.lstrip("/").split("/")
    for pref in prefixes:
        pref_seg = pref.rstrip("/")
        if rel_check.startswith(pref) or f"/{pref}" in rel_check:
            return True
        if "/" not in pref_seg and pref_seg in parts[:-1]:
            return True
    return False


def is_doc_file(path_str: str, settings: dict[str, Any]) -> bool:
    norm = _norm_posix(path_str)
    lower_name = os.path.basename(norm).lower()

    # Code/build files that happen to share doc extensions (e.g. CMakeLists.txt, requirements.txt).
    for pat in settings.get("code_file_patterns", DEFAULT_SETTINGS["code_file_patterns"]):
        if pat and fnmatch.fnmatch(lower_name, pat.lower()):
            return False

    ext = Path(lower_name).suffix.lower()
    doc_exts = {e.lower() for e in settings.get("doc_extensions", [])}
    if ext and ext in doc_exts:
        return True
    if not ext:
        doc_names = {
            n.lower()
            for n in settings.get("doc_basenames", DEFAULT_SETTINGS["doc_basenames"])
        }
        if lower_name in doc_names:
            return True
    return False


def file_sha256(path: Path) -> str:
    try:
        if not path.exists():
            return "__DELETED__"
        if path.is_dir():
            return "__DIR__"
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return "__UNREADABLE__"


def _run_git(cwd: str, args: list[str], timeout: float = 4.0) -> tuple[int, bytes]:
    try:
        r = subprocess.run(
            ["git", "-C", cwd, *args],
            capture_output=True,
            timeout=timeout,
        )
        return r.returncode, r.stdout
    except Exception:
        return -1, b""


def git_repo_root(cwd: str, timeout: float = 4.0) -> str:
    if not cwd or not os.path.isdir(cwd):
        return ""
    rc, out = _run_git(cwd, ["rev-parse", "--show-toplevel"], timeout=timeout)
    if rc != 0:
        return ""
    return out.decode("utf-8", "replace").strip()


def git_common_dir(repo_root: str, timeout: float = 4.0) -> str:
    if not repo_root or not os.path.isdir(repo_root):
        return ""
    rc, out = _run_git(repo_root, ["rev-parse", "--git-common-dir"], timeout=timeout)
    if rc != 0:
        return ""
    raw = out.decode("utf-8", "replace").strip()
    if not raw:
        return ""
    return _norm_compare(raw, repo_root)


def git_ref_reflog_count(repo_root: str, ref_name: str = "HEAD", timeout: float = 4.0) -> int:
    if not repo_root or not os.path.isdir(repo_root) or not ref_name:
        return -1
    rc, out = _run_git(repo_root, ["rev-list", "--walk-reflogs", "--count", ref_name], timeout=timeout)
    if rc != 0:
        return -1
    txt = out.decode("utf-8", "replace").strip()
    return int(txt) if txt.isdigit() else -1


def git_reflog_count(repo_root: str, timeout: float = 4.0) -> int:
    return git_ref_reflog_count(repo_root, "HEAD", timeout=timeout)


def _git_dir_norm(repo_root: str, timeout: float = 4.0) -> str:
    if not repo_root or not os.path.isdir(repo_root):
        return ""
    rc, out = _run_git(repo_root, ["rev-parse", "--git-dir"], timeout=timeout)
    if rc != 0:
        return ""
    raw = out.decode("utf-8", "replace").strip()
    return _norm_compare(raw, repo_root) if raw else ""


def _dotgit_identity(repo_root: str) -> str:
    """Return stable filesystem identity of `<repo_root>/.git` across Windows, Linux, and macOS (R7/R8).

    On POSIX, `st_ctime_ns` of a `.git` directory changes on every git write inside `.git/`
    (index.lock, FETCH_HEAD, ORIG_HEAD, etc.), so directories never hash POSIX `st_ctime_ns`.
    Linked worktree `.git` regular files are never modified in place by normal git operations.
    """
    if not repo_root:
        return ""
    try:
        st = os.stat(os.path.join(repo_root, ".git"))
        if stat.S_ISDIR(st.st_mode):
            if os.name == "nt":
                return f"dir:{st.st_dev}:{st.st_ino}:{st.st_ctime_ns}"
            birth = getattr(st, "st_birthtime_ns", None)
            if isinstance(birth, int):
                return f"dir:{st.st_dev}:{st.st_ino}:{birth}"
            return f"dir:{st.st_dev}:{st.st_ino}"
        return f"file:{st.st_dev}:{st.st_ino}:{st.st_ctime_ns}"
    except Exception:
        return ""


def _reflog_prefix_digest(
    repo_root: str,
    ref_name: str,
    count: int,
    timeout: float = 4.0,
) -> str:
    """Return SHA-256 of the oldest `count` raw reflog lines for `ref_name` (R7 HIGH-2)."""
    if not repo_root or not ref_name or count <= 0:
        return ""
    rc, out = _run_git(repo_root, ["rev-parse", "--git-path", f"logs/{ref_name}"], timeout=timeout)
    if rc != 0:
        return "__ERROR__"
    raw_p = out.decode("utf-8", "replace").strip()
    if not raw_p:
        return "__ERROR__"
    log_path = Path(repo_root) / raw_p
    try:
        if not log_path.is_file():
            return "__ERROR__"
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if len(lines) < count:
            return "__ERROR__"
        return hashlib.sha256("\n".join(lines[:count]).encode("utf-8")).hexdigest()
    except Exception:
        return "__ERROR__"


def _git_root_for_file(
    abs_p: str,
    cache: dict[str, str],
    timeout: float = 4.0,
) -> str:
    """Resolve the exact enclosing git worktree/repo root for abs_p (distinguishing nested worktrees)."""
    cur = os.path.dirname(abs_p)
    while cur and not os.path.isdir(cur):
        parent = os.path.dirname(cur)
        if parent == cur:
            return ""
        cur = parent
    if not cur:
        return ""
    key = cur.lower() if os.name == "nt" else cur
    if key not in cache:
        root = git_repo_root(cur, timeout=timeout)
        cache[key] = _resolve_abs(root) if root else ""
    return cache[key]


def _parse_porcelain_z(raw: bytes) -> list[str]:
    paths: list[str] = []
    if not raw:
        return paths
    tokens = raw.split(b"\x00")
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        i += 1
        if not tok or len(tok) < 4:
            continue
        status = tok[:2].decode("ascii", "replace")
        p = tok[3:].decode("utf-8", "replace")
        if p:
            paths.append(_norm_posix(p))
        if "R" in status or "C" in status:
            if i < len(tokens):
                orig = tokens[i].decode("utf-8", "replace")
                i += 1
                if orig:
                    paths.append(_norm_posix(orig))
    return paths


def _parse_nul_paths(raw: bytes) -> list[str]:
    if not raw:
        return []
    return [_norm_posix(t.decode("utf-8", "replace")) for t in raw.split(b"\x00") if t]


def snapshot_git_baseline(
    cwd: str,
    settings: dict[str, Any],
    artifact_dir: str,
    timeout: float = 4.0,
) -> dict[str, Any]:
    root = git_repo_root(cwd, timeout=timeout)
    if not root:
        return {"repo_root": "", "common_dir": "", "head": "", "reflog_count": -1, "dirty_hashes": {}, "git_ok": False}

    rc_head, out_head = _run_git(root, ["rev-parse", "HEAD"], timeout=timeout)
    head = out_head.decode("utf-8", "replace").strip() if rc_head == 0 else ""
    reflog_cnt = git_reflog_count(root, timeout=timeout) if head else 0
    reflog_prefix = _reflog_prefix_digest(root, "HEAD", reflog_cnt, timeout=timeout) if reflog_cnt > 0 else ""
    if reflog_prefix == "__ERROR__":
        reflog_prefix = ""
    common = git_common_dir(root, timeout=timeout)
    gdir = _git_dir_norm(root, timeout=timeout)
    dotgit_id = _dotgit_identity(root)

    rc_st, out_st = _run_git(root, ["status", "--porcelain=v1", "-z", "-uall"], timeout=timeout)
    dirty_paths = _parse_porcelain_z(out_st) if rc_st == 0 else []
    git_ok = (rc_st == 0) and (rc_head != -1)

    dirty_hashes: dict[str, str] = {}
    root_path = Path(root)
    for rel in dirty_paths:
        if is_ignored_path(rel, settings, artifact_dir, base_dir=root):
            continue
        dirty_hashes[rel] = file_sha256(root_path / rel)

    return {
        "repo_root": root,
        "common_dir": common,
        "git_dir": gdir,
        "dotgit_id": dotgit_id,
        "head": head,
        "reflog_count": reflog_cnt,
        "reflog_prefix_sha": reflog_prefix,
        "dirty_hashes": dirty_hashes,
        "git_ok": git_ok,
    }


def _git_named_remotes(repo_root: str, timeout: float = 4.0) -> set[str]:
    rc, out = _run_git(repo_root, ["remote"], timeout=timeout)
    if rc != 0:
        return set()
    return {ln.strip() for ln in out.decode("utf-8", "replace").splitlines() if ln.strip()}


_GIT_PULL_VALUE_FLAGS = {
    "--depth", "--deepen", "--shallow-since", "--shallow-exclude", "--negotiation-tip",
    "--negotiation-restrict", "--negotiation-include", "--server-option", "-o",
    "--upload-pack", "-s", "--strategy", "-X", "--strategy-option", "--cleanup",
    "--refmap",
}


def _is_remote_ff_reflog_subject(repo_root: str, subj: str, timeout: float = 4.0) -> bool:
    """Return True if a reflog subject represents a fast-forward pull or remote-tracking merge.

    Rejects local filesystem / `.` pulls (e.g. `git pull --ff-only . local-branch`).
    """
    stripped = subj.strip()
    low = stripped.lower()
    if not low.endswith(": fast-forward"):
        return False
    if low.startswith("pull"):
        prefix = stripped[: -len(": fast-forward")].strip()
        try:
            tokens = _split_shell_tokens(prefix)
        except ValueError:
            return False
        if not tokens or tokens[0].lower() != "pull":
            return False
        pos_args: list[str] = []
        i = 1
        after_ddash = False
        while i < len(tokens):
            t = tokens[i]
            if not after_ddash and t == "--":
                after_ddash = True
                i += 1
                continue
            if not after_ddash and t.startswith("-"):
                if t in _GIT_PULL_VALUE_FLAGS and i + 1 < len(tokens):
                    i += 2
                else:
                    i += 1
                continue
            pos_args.append(t)
            i += 1

        remotes = _git_named_remotes(repo_root, timeout=timeout)
        if not remotes:
            return False
        if pos_args:
            # Explicit repository argument MUST be a configured named remote (not `.`, path, or URL).
            return pos_args[0] in remotes
        # Implicit remote (`git pull` / `git pull --ff-only`): verify current branch's configured remote.
        rc_b, out_b = _run_git(repo_root, ["symbolic-ref", "--short", "HEAD"], timeout=timeout)
        if rc_b != 0:
            return False
        branch = out_b.decode("utf-8", "replace").strip()
        if not branch:
            return False
        rc_r, out_r = _run_git(repo_root, ["config", "--get", f"branch.{branch}.remote"], timeout=timeout)
        if rc_r != 0:
            return False
        cfg_remote = out_r.decode("utf-8", "replace").strip()
        return cfg_remote in remotes

    if low.startswith("merge "):
        # e.g. "merge origin/master: Fast-forward" or "merge refs/remotes/origin/master: Fast-forward"
        rest = stripped[len("merge "):].split(":", 1)[0].strip()
        if rest.startswith("refs/remotes/"):
            rest = rest[len("refs/remotes/"):]
        if not rest:
            return False
        rc, _ = _run_git(repo_root, ["show-ref", "--verify", "--quiet", f"refs/remotes/{rest}"], timeout=timeout)
        return rc == 0
    return False


def _is_clean_remote_ff_pull(
    repo_root: str,
    pass_head: str,
    cur_head: str,
    pass_reflog_count: int = -1,
    timeout: float = 4.0,
) -> bool:
    """Return True only when EVERY reflog move since pass_reflog_count was a remote fast-forward pull/merge."""
    if not repo_root or not pass_head or not cur_head or cur_head == pass_head:
        return False
    if pass_reflog_count < 0:
        return False

    rc_anc, _ = _run_git(repo_root, ["merge-base", "--is-ancestor", pass_head, cur_head], timeout=timeout)
    if rc_anc != 0:
        return False

    rc_rem, out_rem = _run_git(repo_root, ["branch", "-r", "--contains", cur_head], timeout=timeout)
    if rc_rem != 0 or not out_rem.decode("utf-8", "replace").strip():
        return False

    cur_reflog_count = git_reflog_count(repo_root, timeout=timeout)
    delta = cur_reflog_count - pass_reflog_count
    if cur_reflog_count < 0 or delta <= 0 or delta > 200:
        return False

    rc_ref, out_ref = _run_git(
        repo_root, ["reflog", "--format=%H%x09%gs", "-n", str(delta + 1), "HEAD"], timeout=timeout
    )
    if rc_ref != 0:
        return False

    lines = [ln for ln in out_ref.decode("utf-8", "replace").splitlines() if ln.strip()]
    if len(lines) < delta + 1:
        return False

    anchor_parts = lines[delta].split("\t", 1)
    if not anchor_parts or anchor_parts[0].strip() != pass_head:
        return False

    first_parts = lines[0].split("\t", 1)
    if not first_parts or first_parts[0].strip() != cur_head:
        return False

    for ln in lines[:delta]:
        parts = ln.split("\t", 1)
        if len(parts) != 2:
            return False
        if not _is_remote_ff_reflog_subject(repo_root, parts[1], timeout=timeout):
            return False
    return True


_REBASE_ONTO_RE = re.compile(
    r"^(?:rebase|pull\b).*?\(finish\):\s+\S+\s+onto\s+([0-9a-fA-F]{7,40})$",
    re.IGNORECASE,
)
_REBASE_START_RE = re.compile(
    r"^(?:rebase|pull\b).*?\(start\):\s+checkout\s+(\S+)$",
    re.IGNORECASE,
)
_REBASE_STEP_RE = re.compile(
    r"^(?:rebase|pull\b).*?\((?:start|pick|finish)\):",
    re.IGNORECASE,
)
_REBASE_PICK_RE = re.compile(
    r"^(?:rebase|pull\b).*?\(pick\):",
    re.IGNORECASE,
)
_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


def _blob_matches_reviewed(
    repo_root: str,
    rev: str,
    rel: str,
    reviewed_rel_hashes: dict[str, str],
    timeout: float = 4.0,
) -> bool:
    """Return True only when `rev:rel` matches `reviewed_rel_hashes[rel]` byte-for-byte."""
    if rel not in reviewed_rel_hashes:
        return False
    expected = reviewed_rel_hashes[rel]
    rc_b, out_b = _run_git(repo_root, ["show", f"{rev}:{rel}"], timeout=timeout)
    if rc_b == 0:
        blob_sha = hashlib.sha256(out_b).hexdigest()
        if blob_sha == expected:
            return True
        if os.name == "nt" and b"\r\n" not in out_b:
            if hashlib.sha256(out_b.replace(b"\n", b"\r\n")).hexdigest() == expected:
                return True
        return False
    if rc_b == -1:
        # Git timeout/error -> fail closed.
        return False
    # File absent at `rev`: only matches if it was explicitly reviewed as deleted.
    return expected == "__DELETED__"


def _blob_matches_rev(
    repo_root: str,
    rev_a: str,
    rev_b: str,
    rel: str,
    timeout: float = 4.0,
) -> bool:
    """Return True iff `rev_a:rel` and `rev_b:rel` have identical git object IDs (or both absent)."""
    rc_a, out_a = _run_git(repo_root, ["rev-parse", "--verify", f"{rev_a}:{rel}"], timeout=timeout)
    rc_b, out_b = _run_git(repo_root, ["rev-parse", "--verify", f"{rev_b}:{rel}"], timeout=timeout)
    if rc_a == -1 or rc_b == -1:
        return False
    if rc_a != 0 and rc_b != 0:
        return True
    if rc_a != 0 or rc_b != 0:
        return False
    return out_a.decode("utf-8", "replace").strip() == out_b.decode("utf-8", "replace").strip()


def _is_verified_remote_rebase_start(
    repo_root: str,
    subj: str,
    sha: str,
    timeout: float = 4.0,
) -> bool:
    """Return True iff `subj` is a rebase/pull (start) checkout targeting a verified remote commit."""
    m_start = _REBASE_START_RE.match(subj)
    if not m_start or not sha:
        return False
    remote_target = m_start.group(1).strip()
    if not _HEX_SHA_RE.match(remote_target):
        if remote_target.startswith("refs/remotes/"):
            remote_target = remote_target[len("refs/remotes/"):]
        if not remote_target:
            return False
        rc_v, _ = _run_git(
            repo_root,
            ["show-ref", "--verify", "--quiet", f"refs/remotes/{remote_target}"],
            timeout=timeout,
        )
        if rc_v != 0:
            return False
    rc_rem, out_rem = _run_git(repo_root, ["branch", "-r", "--contains", sha], timeout=timeout)
    return rc_rem == 0 and bool(out_rem.decode("utf-8", "replace").strip())


def _reflog_blob_marker(repo_root: str, rev: str, rel: str, timeout: float = 4.0) -> str:
    rc_h, out_h = _run_git(repo_root, ["rev-parse", "--verify", f"{rev}:{rel}"], timeout=timeout)
    if rc_h == 0:
        oid = out_h.decode("utf-8", "replace").strip()
        if oid:
            return f"reflogblob:{oid}"
    return f"reflogrev:{rev}"


def _commit_patch_id(
    repo_root: str,
    parent_rev: str,
    commit_rev: str,
    timeout: float = 4.0,
) -> str | None:
    """Compute stable git patch-id for `parent_rev..commit_rev`. Returns None on git error/timeout."""
    rc_d, diff_bytes = _run_git(
        repo_root, ["diff-tree", "-p", "--binary", parent_rev, commit_rev], timeout=timeout
    )
    if rc_d != 0:
        return None
    if not diff_bytes.strip():
        return ""
    try:
        proc = subprocess.run(
            ["git", "-C", repo_root, "patch-id", "--stable"],
            input=diff_bytes,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            return None
        toks = proc.stdout.decode("utf-8", "replace").strip().split()
        return toks[0] if toks else ""
    except Exception:
        return None


def _collect_allowed_rebase_patch_ids(
    repo_root: str,
    pass_head: str,
    onto_shas: list[str],
    verified_commit_pairs: list[tuple[str, str]],
    timeout: float = 4.0,
) -> set[str] | None:
    """Collect exact `git patch-id --stable` values for commits legitimately on the branch at PASS or verified post-PASS."""
    allowed: set[str] = set()
    seen_commits: set[str] = set()
    for onto_sha in onto_shas:
        if not onto_sha:
            continue
        rc_mb, out_mb = _run_git(repo_root, ["merge-base", pass_head, onto_sha], timeout=timeout)
        if rc_mb != 0:
            return None
        mb = out_mb.decode("utf-8", "replace").strip()
        if not mb:
            return None
        rc_rl, out_rl = _run_git(repo_root, ["rev-list", "--reverse", f"{mb}..{pass_head}"], timeout=timeout)
        if rc_rl != 0:
            return None
        commits = [c.strip() for c in out_rl.decode("utf-8", "replace").splitlines() if c.strip()]
        if len(commits) > 200:
            return None
        for c in commits:
            if c in seen_commits:
                continue
            seen_commits.add(c)
            rc_p, out_p = _run_git(repo_root, ["rev-parse", "--verify", f"{c}^"], timeout=timeout)
            if rc_p == -1:
                return None
            parent = out_p.decode("utf-8", "replace").strip() if rc_p == 0 else EMPTY_TREE_SHA
            pid = _commit_patch_id(repo_root, parent, c, timeout=timeout)
            if pid is None:
                return None
            if pid:
                allowed.add(pid)
    for prev_sha, sha in verified_commit_pairs:
        pid = _commit_patch_id(repo_root, prev_sha, sha, timeout=timeout)
        if pid is None:
            return None
        if pid:
            allowed.add(pid)
    return allowed


def _pre_pass_pr_files(
    repo_root: str,
    pass_head: str,
    diff_base: str,
    timeout: float = 4.0,
) -> set[str] | None:
    """Return paths already modified on the branch before PASS (`merge-base(pass_head, diff_base)..pass_head`).

    Returns None on transient git errors so callers fail closed (R9 MEDIUM-1).
    """
    if not repo_root or not pass_head or not diff_base or diff_base == pass_head:
        return set()
    rc_mb, out_mb = _run_git(repo_root, ["merge-base", pass_head, diff_base], timeout=timeout)
    if rc_mb != 0:
        return None
    mb = out_mb.decode("utf-8", "replace").strip()
    if not mb:
        return None
    if mb == pass_head:
        return set()
    rc_d, out_d = _run_git(repo_root, ["diff", "--name-only", "-z", mb, pass_head], timeout=timeout)
    if rc_d != 0:
        return None
    return set(_parse_nul_paths(out_d))


def _verify_repo_identity(
    repo_root: str,
    snap: dict[str, Any],
    timeout: float = 4.0,
) -> bool:
    """Verify `.git` inode/ctime and git_dir match the recorded snapshot (detects worktree recreate; R7 HIGH-2)."""
    exp_dotgit = str(snap.get("dotgit_id") or "")
    if exp_dotgit:
        cur_dotgit = _dotgit_identity(repo_root)
        if not cur_dotgit or cur_dotgit != exp_dotgit:
            return False
    exp_gdir = str(snap.get("git_dir") or "")
    if exp_gdir:
        cur_gdir = _git_dir_norm(repo_root, timeout=timeout)
        if not cur_gdir or cur_gdir != exp_gdir:
            return False
    return True


def _audit_post_pass_reflog_delta(
    repo_root: str,
    ref_name: str,
    pass_head: str,
    cur_head: str,
    pass_reflog_count: int,
    reviewed_rel_hashes: dict[str, str],
    settings: dict[str, Any],
    artifact_dir: str,
    fmt_key: Any,
    expected_prefix_sha: str = "",
    timeout: float = 4.0,
) -> tuple[dict[str, str], bool]:
    """Audit EVERY reflog transition since PASS (including prefix-digest verification when delta == 0; R6/R7).

    Returns (flagged_code_hashes, ok). If the reflog was truncated/replaced/tampered or git fails, returns ({}, False).
    """
    flagged: dict[str, str] = {}
    if not repo_root or not pass_head or pass_reflog_count < 0:
        return flagged, True

    cur_reflog_count = git_ref_reflog_count(repo_root, ref_name, timeout=timeout)
    if cur_reflog_count < 0 or cur_reflog_count < pass_reflog_count:
        return flagged, False
    if expected_prefix_sha and pass_reflog_count > 0:
        cur_prefix = _reflog_prefix_digest(repo_root, ref_name, pass_reflog_count, timeout=timeout)
        if not cur_prefix or cur_prefix == "__ERROR__" or cur_prefix != expected_prefix_sha:
            return flagged, False
    delta = cur_reflog_count - pass_reflog_count
    if delta == 0:
        if cur_head and cur_head != pass_head:
            # HEAD moved without any reflog growth -> reflog was tampered/truncated.
            return flagged, False
        return flagged, True
    if delta > 200:
        return flagged, False

    rc_ref, out_ref = _run_git(
        repo_root, ["reflog", "--format=%H%x09%gs", "-n", str(delta + 1), ref_name], timeout=timeout
    )
    if rc_ref != 0:
        return flagged, False
    lines = [ln for ln in out_ref.decode("utf-8", "replace").splitlines() if ln.strip()]
    if len(lines) < delta + 1:
        return flagged, False

    anchor_parts = lines[delta].split("\t", 1)
    if not anchor_parts or anchor_parts[0].strip() != pass_head:
        return flagged, False

    # Pass 1: collect verified remote rebase onto SHAs and verified post-PASS local commit pairs
    # so every `(pick)` and `rebase (finish): ... onto <onto>` is authenticated via exact git patch-id (R7 MEDIUM-1).
    verified_onto_shas: list[str] = []
    verified_commit_pairs: list[tuple[str, str]] = []
    for idx, ln in enumerate(lines[:delta]):
        parts = ln.split("\t", 1)
        sha_i = parts[0].strip()
        subj_i = parts[1].strip() if len(parts) > 1 else ""
        prev_i = lines[idx + 1].split("\t", 1)[0].strip()
        low_i = subj_i.lower()
        if not sha_i or not prev_i:
            return flagged, False
        if _is_verified_remote_rebase_start(repo_root, subj_i, sha_i, timeout=timeout):
            if sha_i not in verified_onto_shas:
                verified_onto_shas.append(sha_i)
            continue
        m_onto_i = _REBASE_ONTO_RE.match(subj_i)
        if m_onto_i:
            onto_cand = m_onto_i.group(1)
            rc_rem, out_rem = _run_git(repo_root, ["branch", "-r", "--contains", onto_cand], timeout=timeout)
            if rc_rem == 0 and out_rem.decode("utf-8", "replace").strip():
                if onto_cand not in verified_onto_shas:
                    verified_onto_shas.append(onto_cand)
            continue
        if low_i.startswith("commit") and sha_i != prev_i:
            rc_cd, out_cd = _run_git(repo_root, ["diff", "--name-only", "-z", prev_i, sha_i], timeout=timeout)
            if rc_cd != 0:
                return flagged, False
            all_reviewed = True
            for rel in sorted(set(_parse_nul_paths(out_cd))):
                if is_ignored_path(rel, settings, artifact_dir, base_dir=repo_root) or is_doc_file(rel, settings):
                    continue
                if not _blob_matches_reviewed(repo_root, sha_i, rel, reviewed_rel_hashes, timeout=timeout):
                    all_reviewed = False
                    break
            if all_reviewed:
                verified_commit_pairs.append((prev_i, sha_i))

    allowed_pids: set[str] | None = None
    allowed_pids_loaded = False

    def _get_allowed_pids() -> set[str] | None:
        nonlocal allowed_pids, allowed_pids_loaded
        if not allowed_pids_loaded:
            allowed_pids_loaded = True
            if verified_onto_shas:
                allowed_pids = _collect_allowed_rebase_patch_ids(
                    repo_root, pass_head, verified_onto_shas, verified_commit_pairs, timeout=timeout
                )
            else:
                allowed_pids = set()
        return allowed_pids

    for idx, ln in enumerate(lines[:delta]):
        parts = ln.split("\t", 1)
        sha = parts[0].strip()
        subj = parts[1].strip() if len(parts) > 1 else ""
        prev_sha = lines[idx + 1].split("\t", 1)[0].strip()
        if not sha or not prev_sha:
            return flagged, False
        if sha == prev_sha or sha == pass_head:
            continue
        if _is_remote_ff_reflog_subject(repo_root, subj, timeout=timeout):
            continue
        if _is_verified_remote_rebase_start(repo_root, subj, sha, timeout=timeout):
            continue

        # Branch-reflog `rebase (finish): refs/heads/<br> onto <onto_sha>`: authenticate every commit in onto..sha by patch-id.
        m_onto = _REBASE_ONTO_RE.match(subj)
        if m_onto:
            onto_sha = m_onto.group(1)
            rc_rem, out_rem = _run_git(repo_root, ["branch", "-r", "--contains", onto_sha], timeout=timeout)
            if rc_rem == 0 and out_rem.decode("utf-8", "replace").strip():
                pids = _get_allowed_pids()
                if pids is None:
                    return flagged, False
                rc_rl, out_rl = _run_git(repo_root, ["rev-list", "--reverse", f"{onto_sha}..{sha}"], timeout=timeout)
                if rc_rl != 0:
                    return flagged, False
                rebased_cs = [c.strip() for c in out_rl.decode("utf-8", "replace").splitlines() if c.strip()]
                if len(rebased_cs) > 200:
                    return flagged, False
                for c in rebased_cs:
                    rc_p, out_p = _run_git(repo_root, ["rev-parse", "--verify", f"{c}^"], timeout=timeout)
                    if rc_p == -1:
                        return flagged, False
                    c_parent = out_p.decode("utf-8", "replace").strip() if rc_p == 0 else EMPTY_TREE_SHA
                    rc_cd, out_cd = _run_git(repo_root, ["diff", "--name-only", "-z", c_parent, c], timeout=timeout)
                    if rc_cd != 0:
                        return flagged, False
                    code_rels = [
                        rel
                        for rel in sorted(set(_parse_nul_paths(out_cd)))
                        if not is_ignored_path(rel, settings, artifact_dir, base_dir=repo_root)
                        and not is_doc_file(rel, settings)
                    ]
                    if not code_rels:
                        continue
                    pid = _commit_patch_id(repo_root, c_parent, c, timeout=timeout)
                    if pid is None:
                        return flagged, False
                    if pid and pid in pids:
                        continue
                    for rel in code_rels:
                        flagged[fmt_key(rel)] = _reflog_blob_marker(repo_root, c, rel, timeout=timeout)
                continue

        rc_d, out_d = _run_git(repo_root, ["diff", "--name-only", "-z", prev_sha, sha], timeout=timeout)
        if rc_d != 0:
            return flagged, False
        code_rels = [
            rel
            for rel in sorted(set(_parse_nul_paths(out_d)))
            if not is_ignored_path(rel, settings, artifact_dir, base_dir=repo_root)
            and not is_doc_file(rel, settings)
        ]
        if not code_rels:
            continue

        # Authenticate every `rebase (pick)` by exact git patch-id (allows clean multi-commit PR rebases
        # AND blocks `git rebase --apply --continue` conflict smuggling; R7 MEDIUM-1).
        if _REBASE_PICK_RE.match(subj):
            pids = _get_allowed_pids()
            if pids is None:
                return flagged, False
            pid = _commit_patch_id(repo_root, prev_sha, sha, timeout=timeout)
            if pid is None:
                return flagged, False
            if pid and pid in pids:
                continue
            for rel in code_rels:
                flagged[fmt_key(rel)] = _reflog_blob_marker(repo_root, sha, rel, timeout=timeout)
            continue

        for rel in code_rels:
            if _blob_matches_reviewed(repo_root, sha, rel, reviewed_rel_hashes, timeout=timeout):
                continue
            flagged[fmt_key(rel)] = _reflog_blob_marker(repo_root, sha, rel, timeout=timeout)

    return flagged, True


def _audit_pre_pass_reflog_delta(
    repo_root: str,
    ref_name: str,
    base_head: str,
    cur_head: str,
    base_reflog_count: int,
    settings: dict[str, Any],
    artifact_dir: str,
    fmt_key: Any,
    expected_prefix_sha: str = "",
    timeout: float = 4.0,
) -> tuple[dict[str, str], bool]:
    """Audit EVERY non-remote-FF reflog transition since turn/worktree baseline (blocks commit+push+reset & reflog replacement; R6/R7).

    Returns (flagged_code_hashes, ok). Fails closed if reflog was truncated/replaced/tampered or git fails.
    """
    flagged: dict[str, str] = {}
    if not repo_root or not base_head or base_reflog_count < 0:
        return flagged, True

    cur_reflog_count = git_ref_reflog_count(repo_root, ref_name, timeout=timeout)
    if cur_reflog_count < 0 or cur_reflog_count < base_reflog_count:
        return flagged, False
    if expected_prefix_sha and base_reflog_count > 0:
        cur_prefix = _reflog_prefix_digest(repo_root, ref_name, base_reflog_count, timeout=timeout)
        if not cur_prefix or cur_prefix == "__ERROR__" or cur_prefix != expected_prefix_sha:
            return flagged, False
    delta = cur_reflog_count - base_reflog_count
    if delta == 0:
        if cur_head and cur_head != base_head:
            return flagged, False
        return flagged, True
    if delta > 200:
        return flagged, False

    rc_ref, out_ref = _run_git(
        repo_root, ["reflog", "--format=%H%x09%gs", "-n", str(delta + 1), ref_name], timeout=timeout
    )
    if rc_ref != 0:
        return flagged, False
    lines = [ln for ln in out_ref.decode("utf-8", "replace").splitlines() if ln.strip()]
    if len(lines) < delta + 1:
        return flagged, False

    anchor_parts = lines[delta].split("\t", 1)
    if not anchor_parts or anchor_parts[0].strip() != base_head:
        return flagged, False

    for idx, ln in enumerate(lines[:delta]):
        parts = ln.split("\t", 1)
        sha = parts[0].strip()
        subj = parts[1].strip() if len(parts) > 1 else ""
        prev_sha = lines[idx + 1].split("\t", 1)[0].strip()
        if not sha or not prev_sha:
            return flagged, False
        if sha == prev_sha or sha == base_head:
            continue
        if _is_remote_ff_reflog_subject(repo_root, subj, timeout=timeout):
            continue
        rc_d, out_d = _run_git(repo_root, ["diff", "--name-only", "-z", prev_sha, sha], timeout=timeout)
        if rc_d != 0:
            return flagged, False
        for rel in sorted(set(_parse_nul_paths(out_d))):
            if is_ignored_path(rel, settings, artifact_dir, base_dir=repo_root) or is_doc_file(rel, settings):
                continue
            flagged[fmt_key(rel)] = _reflog_blob_marker(repo_root, sha, rel, timeout=timeout)

    return flagged, True


def _effective_rebase_diff_base(
    repo_root: str,
    ref_name: str,
    pass_head: str,
    cur_head: str,
    reviewed_rel_hashes: dict[str, str],
    settings: dict[str, Any],
    artifact_dir: str,
    pass_reflog_count: int = -1,
    timeout: float = 4.0,
) -> str:
    """Return remote rebase `onto` SHA if ref_name cleanly rebased onto a remote upstream commit.

    Pinned strictly to `pass_reflog_count`, rejects any checkout/reset/cherry-pick/conflict-continue
    entry, verifies every post-PASS `commit*` transition touched strictly reviewed files, AND
    authenticates every `rebase (pick)` (and `onto..sha` commit) by exact `git patch-id --stable`
    (supporting clean multi-commit PR rebases while blocking `--apply --continue` smuggling; R7 MEDIUM-1).
    """
    if not repo_root or not pass_head or not cur_head or cur_head == pass_head:
        return pass_head
    if pass_reflog_count < 0:
        return pass_head

    cur_reflog_count = git_ref_reflog_count(repo_root, ref_name, timeout=timeout)
    delta = cur_reflog_count - pass_reflog_count
    if cur_reflog_count < 0 or delta <= 0 or delta > 200:
        return pass_head

    rc_ref, out_ref = _run_git(
        repo_root, ["reflog", "--format=%H%x09%gs", "-n", str(delta + 1), ref_name], timeout=timeout
    )
    if rc_ref != 0:
        return pass_head
    lines = [ln for ln in out_ref.decode("utf-8", "replace").splitlines() if ln.strip()]
    if len(lines) < delta + 1:
        return pass_head

    anchor_parts = lines[delta].split("\t", 1)
    if not anchor_parts or anchor_parts[0].strip() != pass_head:
        return pass_head

    # Scan the ENTIRE exact delta window (never break early on sha == pass_head).
    onto_sha = ""
    all_onto_shas: list[str] = []
    local_commit_shas: set[str] = set()
    verified_commit_pairs: list[tuple[str, str]] = []
    pick_pairs: list[tuple[str, str]] = []
    onto_finish_pairs: list[tuple[str, str]] = []

    for idx, ln in enumerate(lines[:delta]):
        parts = ln.split("\t", 1)
        sha = parts[0].strip()
        subj = parts[1].strip() if len(parts) > 1 else ""
        low = subj.lower()
        prev_sha = lines[idx + 1].split("\t", 1)[0].strip()

        m_onto = _REBASE_ONTO_RE.match(subj)
        m_start = _REBASE_START_RE.match(subj)
        if m_onto:
            cand = m_onto.group(1)
            if not onto_sha:
                onto_sha = cand
            if cand not in all_onto_shas:
                all_onto_shas.append(cand)
            onto_finish_pairs.append((cand, sha))
            continue
        if m_start:
            remote_target = m_start.group(1).strip()
            valid_start = False
            if _HEX_SHA_RE.match(remote_target):
                valid_start = True
            else:
                if remote_target.startswith("refs/remotes/"):
                    remote_target = remote_target[len("refs/remotes/"):]
                if remote_target:
                    rc_v, _ = _run_git(
                        repo_root,
                        ["show-ref", "--verify", "--quiet", f"refs/remotes/{remote_target}"],
                        timeout=timeout,
                    )
                    if rc_v == 0:
                        valid_start = True
            if valid_start:
                if not onto_sha:
                    onto_sha = sha
                if sha not in all_onto_shas:
                    all_onto_shas.append(sha)
            continue
        if _REBASE_PICK_RE.match(subj):
            if not prev_sha:
                return pass_head
            pick_pairs.append((prev_sha, sha))
            continue
        if _REBASE_STEP_RE.match(subj):
            continue
        if low.startswith("commit"):
            # Verify EVERY post-PASS local commit touched ONLY reviewed files with exact reviewed bytes (R5 HIGH-3).
            if not prev_sha:
                return pass_head
            rc_cd, out_cd = _run_git(
                repo_root, ["diff", "--name-only", "-z", prev_sha, sha], timeout=timeout
            )
            if rc_cd != 0:
                return pass_head
            for rel in sorted(set(_parse_nul_paths(out_cd))):
                if is_ignored_path(rel, settings, artifact_dir, base_dir=repo_root) or is_doc_file(rel, settings):
                    continue
                if not _blob_matches_reviewed(repo_root, sha, rel, reviewed_rel_hashes, timeout=timeout):
                    return pass_head
            local_commit_shas.add(sha)
            if sha != prev_sha:
                verified_commit_pairs.append((prev_sha, sha))
            continue
        if _is_remote_ff_reflog_subject(repo_root, subj, timeout=timeout):
            continue
        # Reject checkout:, reset:, cherry-pick:, rebase (continue/edit/squash/fixup/skip), local merges, etc.
        return pass_head

    if not onto_sha or onto_sha in local_commit_shas:
        return pass_head
    rc_mb, out_mb = _run_git(repo_root, ["merge-base", pass_head, onto_sha], timeout=timeout)
    if rc_mb != 0 or not out_mb.decode("utf-8", "replace").strip():
        return pass_head
    rc_a2, _ = _run_git(repo_root, ["merge-base", "--is-ancestor", onto_sha, cur_head], timeout=timeout)
    if rc_a2 != 0:
        return pass_head
    rc_rem, out_rem = _run_git(repo_root, ["branch", "-r", "--contains", onto_sha], timeout=timeout)
    if rc_rem != 0 or not out_rem.decode("utf-8", "replace").strip():
        return pass_head

    # Authenticate every `(pick)` and `rebase (finish): ... onto <onto>` commit via exact patch-id (R7 MEDIUM-1).
    if pick_pairs or onto_finish_pairs:
        allowed_pids = _collect_allowed_rebase_patch_ids(
            repo_root, pass_head, all_onto_shas or [onto_sha], verified_commit_pairs, timeout=timeout
        )
        if allowed_pids is None:
            return pass_head
        for p_prev, p_sha in pick_pairs:
            rc_pd, out_pd = _run_git(repo_root, ["diff", "--name-only", "-z", p_prev, p_sha], timeout=timeout)
            if rc_pd != 0:
                return pass_head
            has_code = any(
                not is_ignored_path(rel, settings, artifact_dir, base_dir=repo_root)
                and not is_doc_file(rel, settings)
                for rel in set(_parse_nul_paths(out_pd))
            )
            if not has_code:
                continue
            pid = _commit_patch_id(repo_root, p_prev, p_sha, timeout=timeout)
            if not pid or pid not in allowed_pids:
                return pass_head
        for o_sha, f_sha in onto_finish_pairs:
            rc_rl, out_rl = _run_git(repo_root, ["rev-list", "--reverse", f"{o_sha}..{f_sha}"], timeout=timeout)
            if rc_rl != 0:
                return pass_head
            rebased_cs = [c.strip() for c in out_rl.decode("utf-8", "replace").splitlines() if c.strip()]
            if len(rebased_cs) > 200:
                return pass_head
            for c in rebased_cs:
                rc_p, out_p = _run_git(repo_root, ["rev-parse", "--verify", f"{c}^"], timeout=timeout)
                if rc_p == -1:
                    return pass_head
                c_parent = out_p.decode("utf-8", "replace").strip() if rc_p == 0 else EMPTY_TREE_SHA
                rc_cd, out_cd = _run_git(repo_root, ["diff", "--name-only", "-z", c_parent, c], timeout=timeout)
                if rc_cd != 0:
                    return pass_head
                has_code = any(
                    not is_ignored_path(rel, settings, artifact_dir, base_dir=repo_root)
                    and not is_doc_file(rel, settings)
                    for rel in set(_parse_nul_paths(out_cd))
                )
                if not has_code:
                    continue
                pid = _commit_patch_id(repo_root, c_parent, c, timeout=timeout)
                if not pid or pid not in allowed_pids:
                    return pass_head

    return onto_sha


def _check_git_repo_post_pass(
    repo_seal: dict[str, Any],
    reviewed_rel_hashes: dict[str, str],
    settings: dict[str, Any],
    artifact_dir: str,
    key_prefix: str = "",
    git_timeout: float = 8.0,
) -> tuple[dict[str, str], list[str], bool]:
    """Check one git repo/worktree for unreviewed code changes after a PASS seal.

    Returns (post_code_hashes, post_doc_files, git_ok).
    If the repo/worktree directory no longer exists (e.g. removed via `git worktree remove`),
    returns ({}, [], True) cleanly.
    """
    repo_root = str(repo_seal.get("repo_root") or "")
    if not repo_root or not os.path.isdir(repo_root):
        return {}, [], True

    pass_head = str(repo_seal.get("head") or "")
    pass_reflog_raw = repo_seal.get("reflog_count", -1)
    pass_reflog_count = pass_reflog_raw if isinstance(pass_reflog_raw, int) and not isinstance(pass_reflog_raw, bool) else -1
    pass_prefix_sha = str(repo_seal.get("reflog_prefix_sha") or "")
    pass_dirty: dict[str, str] = repo_seal.get("dirty_hashes") or {}
    root_path = Path(repo_root)

    if not _verify_repo_identity(repo_root, repo_seal, timeout=git_timeout):
        return {}, [], False

    rc_head, out_head = _run_git(repo_root, ["rev-parse", "HEAD"], timeout=git_timeout)
    if rc_head == -1 or (pass_head and rc_head != 0):
        return {}, [], False
    cur_head = out_head.decode("utf-8", "replace").strip() if rc_head == 0 else ""

    rc_st, out_st = _run_git(
        repo_root, ["status", "--porcelain=v1", "-z", "-uall"], timeout=git_timeout
    )
    if rc_st != 0:
        return {}, [], False

    cur_dirty_paths = _parse_porcelain_z(out_st)
    cur_dirty_set = set(cur_dirty_paths)
    post_code: dict[str, str] = {}
    post_docs: list[str] = []

    def _fmt_key(rel: str) -> str:
        return _norm_posix(f"{key_prefix}/{rel}") if key_prefix else rel

    # 1. Uncommitted dirty/untracked changes since PASS.
    for rel in sorted(cur_dirty_set):
        if is_ignored_path(rel, settings, artifact_dir, base_dir=repo_root):
            continue
        cur_hash = file_sha256(root_path / rel)
        if rel in pass_dirty and cur_hash == pass_dirty[rel]:
            # Untouched pre-PASS dirty file (remains identical even if HEAD moved on other files).
            continue
        if is_doc_file(rel, settings):
            post_docs.append(_fmt_key(rel))
        else:
            post_code[_fmt_key(rel)] = cur_hash

    # 1b. Detect post-PASS shell deletion of reviewed untracked files (`rm`) or revert/reset
    # of reviewed tracked files (`git checkout --` / `git restore` / `git reset --hard`).
    # Clean `git add && git commit` preserves exact bytes on disk (cur_hash == expected_hash).
    for rel, expected_hash in sorted(pass_dirty.items()):
        if rel in cur_dirty_set:
            continue
        if is_ignored_path(rel, settings, artifact_dir, base_dir=repo_root) or is_doc_file(rel, settings):
            continue
        if rel not in reviewed_rel_hashes:
            continue
        cur_hash = file_sha256(root_path / rel)
        if cur_hash != expected_hash:
            post_code[_fmt_key(rel)] = cur_hash

    # 2. Committed changes between pass_head and cur_head (if HEAD moved).
    if cur_head and cur_head != pass_head:
        clean_ff_pull = _is_clean_remote_ff_pull(
            repo_root, pass_head, cur_head, pass_reflog_count=pass_reflog_count, timeout=git_timeout
        )
        if pass_head:
            diff_base = (
                pass_head
                if clean_ff_pull
                else _effective_rebase_diff_base(
                    repo_root,
                    "HEAD",
                    pass_head,
                    cur_head,
                    reviewed_rel_hashes,
                    settings,
                    artifact_dir,
                    pass_reflog_count=pass_reflog_count,
                    timeout=git_timeout,
                )
            )
        else:
            diff_base = EMPTY_TREE_SHA
        rc_d, out_d = _run_git(
            repo_root, ["diff", "--name-only", "-z", diff_base, cur_head], timeout=git_timeout
        )
        if rc_d != 0:
            return post_code, post_docs, False
        pre_turn_pr_files = (
            _pre_pass_pr_files(repo_root, pass_head, diff_base, timeout=git_timeout)
            if (pass_head and diff_base != pass_head)
            else set()
        )
        if pre_turn_pr_files is None:
            return post_code, post_docs, False
        for rel in sorted(set(_parse_nul_paths(out_d))):
            if is_ignored_path(rel, settings, artifact_dir, base_dir=repo_root):
                continue
            if is_doc_file(rel, settings):
                k = _fmt_key(rel)
                if k not in post_docs:
                    post_docs.append(k)
                continue
            cur_hash = file_sha256(root_path / rel)
            if rel in reviewed_rel_hashes:
                if cur_hash == reviewed_rel_hashes[rel]:
                    # Byte-for-byte identical to the reviewed content (clean commit / merge / rebase).
                    continue
                # Reviewed file diverged after PASS (e.g. post-PASS conflict resolution / shell edit)
                # — MUST re-review even if pulled via clean remote fast-forward!
                post_code[_fmt_key(rel)] = cur_hash
                continue
            if clean_ff_pull:
                # Non-reviewed file brought in strictly by a clean remote fast-forward pull/merge
                # (e.g. a colleague's concurrent PR on origin/master).
                continue
            if (
                pre_turn_pr_files
                and rel in pre_turn_pr_files
                and _blob_matches_reviewed(repo_root, pass_head, rel, {rel: cur_hash}, timeout=git_timeout)
            ):
                # Untouched pre-turn PR file cleanly carried across a verified patch-id rebase (R7 MEDIUM-1).
                continue
            post_code[_fmt_key(rel)] = cur_hash

        # Anti-bypass invariant (R3 HIGH-3 / R8 HIGH-3): when rebased onto remote `onto_sha` (diff_base != pass_head),
        # verify EVERY reviewed file AND every pre-turn PR file still matches its pre-rebase bytes on disk so
        # a rebase that drops or alters ANY PR commit cannot escape via an empty `onto_sha..cur_head` diff.
        if pass_head and diff_base != pass_head:
            for rel, expected_hash in sorted(reviewed_rel_hashes.items()):
                if is_ignored_path(rel, settings, artifact_dir, base_dir=repo_root) or is_doc_file(rel, settings):
                    continue
                cur_hash = file_sha256(root_path / rel)
                if cur_hash != expected_hash:
                    post_code[_fmt_key(rel)] = cur_hash
            for rel in sorted(pre_turn_pr_files):
                if rel in reviewed_rel_hashes:
                    continue
                if is_ignored_path(rel, settings, artifact_dir, base_dir=repo_root) or is_doc_file(rel, settings):
                    continue
                cur_hash = file_sha256(root_path / rel)
                if not _blob_matches_reviewed(repo_root, pass_head, rel, {rel: cur_hash}, timeout=git_timeout):
                    post_code[_fmt_key(rel)] = cur_hash

    # 3. Reflog-delta & prefix-digest audit (R6 HIGH-3 / R7 HIGH-2): catch hidden post-PASS commits/merges
    # even if HEAD was reset back to pass_head OR reflog was replaced/padded to match pass_reflog_count.
    if pass_head and pass_reflog_count >= 0:
        audit_code, audit_ok = _audit_post_pass_reflog_delta(
            repo_root,
            "HEAD",
            pass_head,
            cur_head,
            pass_reflog_count,
            reviewed_rel_hashes,
            settings,
            artifact_dir,
            _fmt_key,
            expected_prefix_sha=pass_prefix_sha,
            timeout=git_timeout,
        )
        if not audit_ok:
            return post_code, post_docs, False
        for k, v in audit_code.items():
            if k not in post_code:
                post_code[k] = v

    return post_code, post_docs, True


def _get_valid_pass_seal(
    state: dict[str, Any],
    scan: dict[str, Any],
) -> dict[str, Any] | None:
    """Validate state['pass_seal'] against live transcript verdicts (anti-tampering, crash-safe)."""
    seal = state.get("pass_seal")
    if not isinstance(seal, dict):
        return None
    seal_reply = _strict_nonneg_int(seal.get("reply_step"))
    seal_spawn = _strict_nonneg_int(seal.get("spawn_step"))
    seal_sender = seal.get("sender")
    if seal_reply is None or seal_spawn is None or not isinstance(seal_sender, str) or not seal_sender:
        return None
    turn_start = int(state.get("turn_start_step", 0))
    for v in scan.get("verdicts") or []:
        if (
            int(v.get("reply_step", -1)) == seal_reply
            and int(v.get("spawn_step", -1)) == seal_spawn
            and str(v.get("sender") or "") == seal_sender
            and int(v.get("spawn_step", -1)) >= turn_start
            and bool(v.get("passed"))
        ):
            return seal
    return None


def _reviewed_rel_for_repo(seal: dict[str, Any], repo_seal: dict[str, Any]) -> dict[str, str]:
    by_repo = seal.get("reviewed_rel_hashes_by_repo")
    if isinstance(by_repo, dict):
        common = str(repo_seal.get("common_dir") or "")
        if common and isinstance(by_repo.get(common), dict):
            return by_repo[common]
        root_k = _norm_compare(str(repo_seal.get("repo_root") or ""))
        if root_k and isinstance(by_repo.get(root_k), dict):
            return by_repo[root_k]
    legacy = seal.get("reviewed_rel_hashes")
    return legacy if isinstance(legacy, dict) else {}


def _fallback_disk_check_failed_repo(
    repo_seal: dict[str, Any],
    reviewed_rel: dict[str, str],
    key_prefix: str,
) -> dict[str, str]:
    """Fail-safe disk check when git status/diff fails on a sealed repo."""
    repo_root = str(repo_seal.get("repo_root") or "")
    if not repo_root or not os.path.isdir(repo_root):
        return {}
    root_path = Path(repo_root)
    flagged: dict[str, str] = {}
    def _fmt(rel: str) -> str:
        return _norm_posix(f"{key_prefix}/{rel}") if key_prefix else rel

    for rel, expected in (repo_seal.get("dirty_hashes") or {}).items():
        cur_h = file_sha256(root_path / rel)
        if cur_h != expected:
            flagged[_fmt(rel)] = cur_h
    for rel, expected in reviewed_rel.items():
        cur_h = file_sha256(root_path / rel)
        if cur_h != expected:
            flagged[_fmt(rel)] = cur_h
    if not flagged:
        # Git failed and could not verify whether new untracked/committed files exist -> fail closed.
        flagged[_fmt("__git_verification_failed__")] = "__UNVERIFIED__"
    return flagged


_READONLY_CMDS = {
    "rg", "grep", "select-string", "get-content", "get-childitem", "get-item",
    "get-location", "test-path", "measure-object", "select-object", "where-object",
    "sort-object", "format-table", "format-list", "out-string", "cat", "ls", "dir",
    "head", "tail", "wc", "which", "where", "where.exe", "echo",
    "write-host", "write-output", "pwd", "type", "stat", "file", "diff", "fc",
    "cd", "set-location", "push-location", "pop-location",
}
_READONLY_GIT_SUBCMDS = {
    "status", "diff", "log", "show", "rev-parse", "rev-list", "merge-base",
    "ls-files", "ls-tree", "cat-file", "grep", "blame", "describe", "shortlog",
    "name-rev", "for-each-ref", "show-ref", "diff-tree", "diff-index", "diff-files",
}
_READONLY_GH_PAIRS = {
    ("pr", "view"), ("pr", "diff"), ("pr", "list"), ("pr", "checks"), ("pr", "status"),
    ("issue", "view"), ("issue", "list"), ("issue", "status"),
    ("repo", "view"), ("auth", "status"), ("run", "view"), ("run", "list"),
}
_NON_HEAD_TEST_PREFIXES = (
    ("dotnet", "test"), ("dotnet", "build"), ("pytest",), ("cargo", "test"),
    ("cargo", "check"), ("go", "test"), ("npm", "test"), ("tsc",),
)
_SHELL_MUTATION_TOKENS_RE = re.compile(
    r"(?:>>?|[{}()]|(?<!&)&(?!&)|`|\$\(|\b(?:set-content|out-file|add-content|tee-object|move-item|remove-item|copy-item|new-item|clear-content|rename-item|invoke-expression|iex|start-process|saps|set-item|remove-itemproperty|set-itemproperty)\b)",
    re.IGNORECASE,
)


_SAFE_GIT_GLOBAL_VALUE_FLAGS = {"-C", "--git-dir", "--work-tree", "--namespace"}
_SAFE_GIT_GLOBAL_BOOL_FLAGS = {
    "--no-pager", "-p", "--paginate", "--bare", "--literal-pathspecs",
    "--glob-pathspecs", "--noglob-pathspecs", "--icase-pathspecs",
    "--no-optional-locks", "--no-replace-objects", "--no-lazy-fetch",
}
_SAFE_GIT_GLOBAL_EQ_PREFIXES = ("--git-dir=", "--work-tree=", "--namespace=")


def _skip_safe_git_global_flags(tokens: list[str]) -> int | None:
    """Advance past an explicit allowlist of safe global git options; return subcommand index or None."""
    i = 1
    while i < len(tokens):
        t = tokens[i]
        if t in _SAFE_GIT_GLOBAL_VALUE_FLAGS:
            if i + 1 >= len(tokens):
                return None
            i += 2
            continue
        if t.startswith("-C") and len(t) > 2:
            i += 1
            continue
        if t in _SAFE_GIT_GLOBAL_BOOL_FLAGS or t.startswith(_SAFE_GIT_GLOBAL_EQ_PREFIXES):
            i += 1
            continue
        if t.startswith("-"):
            # Reject unrecognized/unsafe global options (-c, --config-env, --exec-path, etc.).
            return None
        return i
    return None


_UNSAFE_GIT_LONG_PREFIXES: tuple[tuple[str, int], ...] = (
    ("--upload-pack", 4),
    ("--open-files-in-pager", 4),
    ("--exec", 4),
    ("--output", 5),
    ("--ext-diff", 5),
    ("--textconv", 7),
)


def _has_unsafe_git_subcmd_arg(args: list[str]) -> bool:
    for a in args:
        low = a.lower()
        if low.startswith("--"):
            opt = low.split("=", 1)[0]
            for full_opt, min_len in _UNSAFE_GIT_LONG_PREFIXES:
                if len(opt) >= min_len and full_opt.startswith(opt):
                    return True
        elif a.startswith("-"):
            if a.startswith("-o") or "O" in a[1:]:
                return True
    return False


def _classify_run_command(cmd: str) -> tuple[bool, bool]:
    """Return (is_strictly_readonly, could_mutate_git_head). Conservative (fail-closed)."""
    if not cmd or not cmd.strip():
        return True, False
    if _SHELL_MUTATION_TOKENS_RE.search(cmd):
        return False, True

    segments = [s.strip() for s in re.split(r"(?:&&|\|\||[;\r\n|])+", cmd) if s.strip()]
    if not segments:
        return True, False

    all_readonly = True
    any_head_mut = False

    for seg in segments:
        try:
            tokens = _split_shell_tokens(seg)
        except ValueError:
            return False, True
        if not tokens:
            continue
        head_tok = os.path.basename(tokens[0]).lower()
        if head_tok.endswith(".exe"):
            head_tok_noext = head_tok[:-4]
        else:
            head_tok_noext = head_tok

        if head_tok in _READONLY_CMDS or head_tok_noext in _READONLY_CMDS:
            if head_tok_noext == "rg" and any(
                a == "--pre" or a.startswith("--pre=") for a in tokens[1:]
            ):
                return False, True
            continue

        if head_tok_noext == "git":
            sub_idx = _skip_safe_git_global_flags(tokens)
            if sub_idx is None:
                return False, True
            sub = tokens[sub_idx].lower()
            raw_sub_args = tokens[sub_idx + 1 :]
            if _has_unsafe_git_subcmd_arg(raw_sub_args):
                return False, True
            sub_args = [a.lower() for a in raw_sub_args]
            if sub in _READONLY_GIT_SUBCMDS:
                continue
            if sub == "branch" and not any(
                a in ("-d", "-m", "-f", "-c", "--delete", "--move", "--copy", "--force")
                for a in sub_args
            ) and all(a.startswith("-") for a in sub_args):
                continue
            if sub == "worktree" and sub_args and sub_args[0] == "list":
                continue
            if sub == "stash" and sub_args and sub_args[0] in ("list", "show"):
                continue
            if sub == "tag" and (not sub_args or any(a in ("-l", "--list") for a in sub_args)):
                continue
            if sub == "reflog" and (not sub_args or sub_args[0] == "show" or sub_args[0].startswith("-")):
                continue
            return False, True

        if head_tok_noext == "gh":
            if len(tokens) >= 3 and (tokens[1].lower(), tokens[2].lower()) in _READONLY_GH_PAIRS:
                continue
            return False, True

        # Check known test/build commands that cannot move git HEAD.
        low_pair = tuple(
            os.path.basename(t).lower().removesuffix(".exe")
            for t in tokens[:2]
        )
        if any(low_pair[: len(pref)] == pref for pref in _NON_HEAD_TEST_PREFIXES):
            all_readonly = False
            continue

        # Unknown command or script interpreter (python, pwsh, node, etc.): fail closed.
        return False, True

    return all_readonly, any_head_mut


def _is_turn_provably_readonly(state: dict[str, Any], scan: dict[str, Any]) -> bool:
    return (
        int(scan.get("planner_responses", 0)) > 0
        and not scan.get("has_code_edit_tool")
        and not (state.get("tool_edits") or {})
        and not (state.get("tracked_worktrees") or {})
        and not (state.get("pending_worktree_code") or {})
        and not scan.get("has_non_readonly_command")
    )


def _ignore_external_head_move(state: dict[str, Any], scan: dict[str, Any]) -> bool:
    return (
        int(scan.get("planner_responses", 0)) > 0
        and not scan.get("has_code_edit_tool")
        and not (state.get("tool_edits") or {})
        and not (state.get("tracked_worktrees") or {})
        and not (state.get("pending_worktree_code") or {})
        and not scan.get("has_head_mutating_command")
    )


def _split_shell_tokens(seg: str) -> list[str]:
    """Quote- and escape-aware tokenizer preserving Windows paths (e.g. -C"C:\\my dir") while
    handling escaped double quotes (`\\"` and PowerShell `` `" ``) inside double-quoted strings (R14 HIGH-2).
    """
    tokens: list[str] = []
    buf: list[str] = []
    quote = ""
    in_tok = False
    i = 0
    n = len(seg)
    while i < n:
        ch = seg[i]
        if quote == "'":
            if ch == "'":
                quote = ""
            else:
                buf.append(ch)
            i += 1
        elif quote == '"':
            if ch == "\\":
                k = i
                while k < n and seg[k] == "\\":
                    k += 1
                count = k - i
                if k < n and seg[k] == '"':
                    buf.append("\\" * (count // 2))
                    if count % 2 == 1:
                        buf.append('"')
                        i = k + 1
                    else:
                        i = k
                    continue
                buf.append(seg[i:k])
                i = k
                continue
            if ch == "`":
                k = i
                while k < n and seg[k] == "`":
                    k += 1
                count = k - i
                if k < n and seg[k] == '"':
                    buf.append("`" * (count // 2))
                    if count % 2 == 1:
                        buf.append('"')
                        i = k + 1
                    else:
                        i = k
                    continue
                buf.append(seg[i:k])
                i = k
                continue
            if ch == '"':
                quote = ""
            else:
                buf.append(ch)
            i += 1
        else:
            if ch == "\\" and i + 1 < n and seg[i + 1] in ('"', "'"):
                buf.append(seg[i + 1])
                in_tok = True
                i += 2
            elif ch in ('"', "'"):
                quote = ch
                in_tok = True
                i += 1
            elif ch.isspace():
                if in_tok:
                    tokens.append("".join(buf))
                    buf = []
                    in_tok = False
                i += 1
            else:
                buf.append(ch)
                in_tok = True
                i += 1
    if quote:
        raise ValueError("unclosed quote")
    if in_tok:
        tokens.append("".join(buf))
    return tokens


def _path_is_inside_dir(abs_p: str, dir_abs: str) -> bool:
    if not abs_p or not dir_abs:
        return False
    p_cmp = _norm_compare(abs_p)
    d_cmp = _norm_compare(dir_abs).rstrip("/")
    return p_cmp == d_cmp or p_cmp.startswith(d_cmp + "/")


_DIR_CHANGE_CMDS = {"cd", "chdir", "set-location", "sl", "push-location", "pop-location", "pushd", "popd"}


def _has_repo_targeting_git_global_flag(global_tokens: list[str]) -> bool:
    for t in global_tokens:
        low = t.lower()
        if t == "-C" or (t.startswith("-C") and len(t) > 2):
            return True
        if low in ("--git-dir", "--work-tree") or low.startswith(("--git-dir=", "--work-tree=")):
            return True
    return False


_SAFE_CLEANUP_SYNC_FLAGS = {
    "--ff-only", "-q", "--quiet", "-v", "--verbose", "-p", "--prune",
    "--tags", "--no-tags", "--all", "--no-edit", "--no-stat",
    "--progress", "--no-progress", "--",
}


def _all_flags_in_allowlist(sub_args: list[str], allowlist: set[str]) -> bool:
    for a in sub_args:
        if a == "--":
            break
        if a.startswith("-") and a not in allowlist:
            return False
    return True


def _is_pure_cleanup_worktree_remove_cmd(cmd: str) -> bool:
    """Return True ONLY when every segment is pure worktree/branch cleanup, main-repo FF sync, or read-only.

    Blocks compound mutating commands (`edit && commit && push && git worktree remove`) and
    arbitrary-exec / worktree-targeting pulls (`--upload-pack`, `--git-dir`, `cd wt && git pull`)
    while allowing legitimate post-PASS cleanup chains (`git pull --ff-only && git worktree remove && git branch -d`).
    """
    if not cmd or not cmd.strip():
        return False
    if _SHELL_MUTATION_TOKENS_RE.search(cmd):
        return False
    segments = [s.strip() for s in re.split(r"(?:&&|\|\||[;\r\n|])+", cmd) if s.strip()]
    if not segments:
        return False
    saw_remove = False
    saw_dir_change = False
    saw_sync = False
    for seg in segments:
        try:
            tokens = _split_shell_tokens(seg)
        except ValueError:
            return False
        if not tokens:
            continue
        head_tok = os.path.basename(tokens[0]).lower()
        head_noext = head_tok[:-4] if head_tok.endswith(".exe") else head_tok
        if head_tok in _READONLY_CMDS or head_noext in _READONLY_CMDS:
            if head_noext == "rg" and any(a == "--pre" or a.startswith("--pre=") for a in tokens[1:]):
                return False
            if head_noext in _DIR_CHANGE_CMDS:
                saw_dir_change = True
            continue
        if head_noext != "git":
            return False
        sub_idx = _skip_safe_git_global_flags(tokens)
        if sub_idx is None:
            return False
        sub = tokens[sub_idx].lower()
        raw_sub_args = tokens[sub_idx + 1 :]
        if _has_unsafe_git_subcmd_arg(raw_sub_args):
            return False
        sub_args = [a.lower() for a in raw_sub_args]
        global_flags = tokens[1:sub_idx]
        if sub == "worktree" and sub_args and sub_args[0] == "remove":
            saw_remove = True
            continue
        if sub == "worktree" and sub_args and sub_args[0] in ("prune", "list"):
            continue
        if sub == "branch" and any(a in ("-d", "--delete") for a in sub_args):
            continue
        if sub == "fetch" and not _has_repo_targeting_git_global_flag(global_flags) and _all_flags_in_allowlist(sub_args, _SAFE_CLEANUP_SYNC_FLAGS):
            saw_sync = True
            continue
        if sub in ("pull", "merge") and "--ff-only" in sub_args and not _has_repo_targeting_git_global_flag(global_flags) and _all_flags_in_allowlist(sub_args, _SAFE_CLEANUP_SYNC_FLAGS):
            saw_sync = True
            continue
        if sub in _READONLY_GIT_SUBCMDS:
            continue
        return False
    if saw_sync and saw_dir_change:
        return False
    return saw_remove


_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_WORKTREE_REMOVAL_KW_RE = re.compile(
    r"\b(?:remove|rm|rmdir|remove-item|rmtree|unlink|prune|rd|ri|del|erase|mv|move|move-item|rename|rename-item)\b",
    re.IGNORECASE,
)


def _is_dynamic_token(tok: str) -> bool:
    return bool(tok) and ("__DYNAMIC__" in tok or "$" in tok or (os.name == "nt" and "%" in tok))


def _find_matching_dollar_paren(cmd: str, start: int) -> int:
    """Given cmd[start:start+2] == '$(', return index of its matching ')' or -1 (quote- & nesting-aware)."""
    n = len(cmd)
    k = start + 2
    depth = 1
    quote = ""
    while k < n:
        c = cmd[k]
        if quote == "'":
            if c == "'":
                quote = ""
            k += 1
            continue
        if quote == '"':
            if c == "\\" and k + 1 < n:
                k += 2
                continue
            if c == "$" and k + 1 < n and cmd[k + 1] == "(":
                nested_end = _find_matching_dollar_paren(cmd, k)
                if nested_end >= 0:
                    k = nested_end + 1
                    continue
            if c == '"':
                quote = ""
            k += 1
            continue
        if c == "\\" and k + 1 < n and cmd[k + 1] in ("'", '"', "`", "(", ")"):
            k += 2
            continue
        if c == "'" and cmd.find("'", k + 1) != -1:
            quote = "'"
            k += 1
            continue
        if c == '"':
            quote = '"'
            k += 1
            continue
        if c == "$" and k + 1 < n and cmd[k + 1] == "(":
            depth += 1
            k += 2
            continue
        if c == "(":
            depth += 1
            k += 1
            continue
        if c == ")":
            depth -= 1
            if depth == 0:
                return k
            k += 1
            continue
        k += 1
    return -1


def _scan_closing_backtick(cmd: str, start: int) -> int:
    """Find closing backtick after `start`, quote-aware with apostrophe-safe fallback (R13 MEDIUM-2)."""
    n = len(cmd)
    q = ""
    k = start
    while k < n:
        c = cmd[k]
        if q == "'":
            if c == "'":
                q = ""
        elif q == '"':
            if c == "\\" and k + 1 < n:
                k += 2
                continue
            if c == '"':
                q = ""
        else:
            if c == "\\" and k + 1 < n and cmd[k + 1] in ("'", '"', "`"):
                k += 2
                continue
            if c == "'" and cmd.find("'", k + 1) != -1:
                q = "'"
            elif c == '"':
                q = '"'
            elif c == "`":
                return k
        k += 1
    # Fallback when an unmatched quote (e.g. apostrophe `it's`) prevented finding the closing backtick.
    k = start
    while k < n:
        c = cmd[k]
        if c == "\\" and k + 1 < n:
            k += 2
            continue
        if c == "`":
            return k
        k += 1
    return -1


def _find_matching_backtick(cmd: str, start: int, in_dquote: bool) -> int:
    """Return index of matching POSIX closing backtick, or -1 if cmd[start] is a PowerShell escape (R13/R14)."""
    n = len(cmd)
    if start + 1 >= n:
        return -1
    nxt = cmd[start + 1]
    if nxt in ("\r", "\n", "`"):
        return -1
    if in_dquote:
        if nxt == '"':
            return -1
        if nxt.lower() in ("0", "a", "b", "e", "f", "n", "r", "t", "v"):
            if start + 2 >= n or cmd[start + 2] in " \t\r\n;|&)}\"'`":
                return -1
        end_idx = _scan_closing_backtick(cmd, start + 1)
        if end_idx < 0:
            return -1
        if nxt in ("'", "$") or nxt.lower() in ("0", "a", "b", "e", "f", "n", "r", "t", "v"):
            span = cmd[start + 1 : end_idx]
            if not any(ch in span for ch in " \t;|&"):
                return -1
        return end_idx
    if nxt.lower() in ("0", "a", "b", "e", "f", "n", "r", "t", "v"):
        if start + 2 >= n or cmd[start + 2] in " \t\r\n;|&)}\"'`":
            return -1
    return _scan_closing_backtick(cmd, start + 1)


def _split_shell_segments_with_groups(cmd: str) -> list[str]:
    """Quote-aware shell segment splitter supporting pipes (`|`), grouping (`(...)`, `{...}`),
    inline/double-quoted command substitutions (`$(...)`, backticks), and PowerShell escapes (R10/R11/R12/R13).

    Keeps enclosing outer command tokens and double-quoted wrapper scripts intact by substituting
    inline `$(...)`/backtick spans with `__DYNAMIC__` while emitting the inner subshell commands
    inside balanced `"$(" ... ")"` / `` "`(" ... "`)" `` markers for subshell cwd isolation.
    """
    items: list[str] = []
    buf: list[str] = []
    pending_subs: list[tuple[str, str, str]] = []
    quote = ""
    i = 0
    n = len(cmd)

    def _flush() -> None:
        seg = "".join(buf).strip()
        buf.clear()
        if seg:
            items.append(seg)
        if pending_subs:
            subs = list(pending_subs)
            pending_subs.clear()
            for open_m, inner_c, close_m in subs:
                items.append(open_m)
                items.extend(_split_shell_segments_with_groups(inner_c))
                items.append(close_m)

    while i < n:
        ch = cmd[i]

        if quote == "'":
            buf.append(ch)
            if ch == "'":
                quote = ""
            i += 1
            continue

        if quote == '"':
            if ch == "\\":
                k = i
                while k < n and cmd[k] == "\\":
                    k += 1
                count = k - i
                if k < n and cmd[k] == '"':
                    buf.append(cmd[i:k])
                    if count % 2 == 1:
                        buf.append('"')
                        i = k + 1
                    else:
                        i = k
                    continue
                if count == 1 and k < n and cmd[k] in ("$", "`"):
                    buf.append(cmd[i : k + 1])
                    i = k + 1
                    continue
                buf.append(cmd[i:k])
                i = k
                continue
            if ch == "$" and i + 1 < n and cmd[i + 1] == "(":
                end_idx = _find_matching_dollar_paren(cmd, i)
                if end_idx >= 0:
                    buf.append("__DYNAMIC__")
                    pending_subs.append(("$(", cmd[i + 2 : end_idx], ")"))
                    i = end_idx + 1
                    continue
            if ch == "`":
                k = i
                while k < n and cmd[k] == "`":
                    k += 1
                count = k - i
                if k < n and cmd[k] == '"':
                    buf.append(cmd[i:k])
                    if count % 2 == 1:
                        buf.append('"')
                        i = k + 1
                    else:
                        i = k
                    continue
                if count == 1:
                    end_idx = _find_matching_backtick(cmd, i, in_dquote=True)
                    if end_idx >= 0:
                        buf.append("__DYNAMIC__")
                        pending_subs.append(("`(", cmd[i + 1 : end_idx], "`)"))
                        i = end_idx + 1
                        continue
                    if i + 1 < n and cmd[i + 1] in ("'", "$"):
                        buf.append(ch)
                        buf.append(cmd[i + 1])
                        i += 2
                        continue
                buf.append(cmd[i:k])
                i = k
                continue
            buf.append(ch)
            if ch == '"':
                quote = ""
            i += 1
            continue

        if ch == "\\" and i + 1 < n and cmd[i + 1] in ("'", '"', "`"):
            buf.append(ch)
            buf.append(cmd[i + 1])
            i += 2
            continue
        if ch == "'":
            if cmd.find("'", i + 1) != -1:
                quote = "'"
            buf.append(ch)
            i += 1
            continue
        if ch == '"':
            quote = '"'
            buf.append(ch)
            i += 1
            continue
        if ch == "&" and i + 1 < n and cmd[i + 1] == "&":
            _flush()
            i += 2
            continue
        if ch == "|" and i + 1 < n and cmd[i + 1] == "|":
            _flush()
            i += 2
            continue
        if ch == "$" and i + 1 < n and cmd[i + 1] == "(":
            end_idx = _find_matching_dollar_paren(cmd, i)
            if end_idx >= 0:
                buf.append("__DYNAMIC__")
                pending_subs.append(("$(", cmd[i + 2 : end_idx], ")"))
                i = end_idx + 1
                continue
        if ch == "`":
            end_idx = _find_matching_backtick(cmd, i, in_dquote=False)
            if end_idx >= 0:
                buf.append("__DYNAMIC__")
                pending_subs.append(("`(", cmd[i + 1 : end_idx], "`)"))
                i = end_idx + 1
                continue
            buf.append(ch)
            i += 1
            continue
        if ch in (";", "&", "|", "\r", "\n", "{", "}"):
            _flush()
            i += 1
            continue
        if ch == "(":
            _flush()
            items.append("(")
            i += 1
            continue
        if ch == ")":
            _flush()
            items.append(")")
            i += 1
            continue
        buf.append(ch)
        i += 1
    _flush()
    return items


def _strip_command_prefixes(tokens: list[str], cur_cwd: str) -> tuple[list[str], str]:
    """Strip leading POSIX env assignments (`FOO=1`), PowerShell `&`, and `env`/`command`/`exec`/`nohup`/`time` wrappers (R13 HIGH-1)."""
    while tokens:
        t0 = tokens[0]
        if t0 == "&" and len(tokens) > 1:
            tokens = tokens[1:]
            continue
        if _ENV_ASSIGN_RE.match(t0):
            tokens = tokens[1:]
            continue
        h = os.path.basename(t0).lower()
        if h.endswith(".exe"):
            h = h[:-4]
        if h == "env":
            j = 1
            split_prefix: list[str] = []
            while j < len(tokens):
                a = tokens[j]
                if a == "--":
                    j += 1
                    break
                if a in ("-u", "--unset") and j + 1 < len(tokens):
                    j += 2
                    continue
                if a in ("-S", "--split-string") and j + 1 < len(tokens):
                    raw_s = tokens[j + 1]
                    try:
                        split_prefix = _split_shell_tokens(raw_s)
                    except ValueError:
                        split_prefix = raw_s.split()
                    j += 2
                    break
                if a.startswith("--split-string="):
                    raw_s = a.split("=", 1)[1]
                    try:
                        split_prefix = _split_shell_tokens(raw_s)
                    except ValueError:
                        split_prefix = raw_s.split()
                    j += 1
                    break
                if a in ("-C", "--chdir") and j + 1 < len(tokens):
                    cur_cwd = _resolve_abs(tokens[j + 1], cur_cwd)
                    j += 2
                    continue
                if a.startswith("-C") and len(a) > 2:
                    cur_cwd = _resolve_abs(a[2:], cur_cwd)
                    j += 1
                    continue
                if a.startswith("--chdir="):
                    cur_cwd = _resolve_abs(a.split("=", 1)[1], cur_cwd)
                    j += 1
                    continue
                if a.startswith("-") or _ENV_ASSIGN_RE.match(a):
                    j += 1
                    continue
                break
            tokens = split_prefix + tokens[j:]
            continue
        if h == "command":
            j = 1
            while j < len(tokens) and tokens[j].startswith("-"):
                if tokens[j] == "--":
                    j += 1
                    break
                j += 1
            tokens = tokens[j:]
            continue
        if h == "exec":
            j = 1
            while j < len(tokens) and tokens[j].startswith("-"):
                if tokens[j] == "--":
                    j += 1
                    break
                if tokens[j] == "-a" and j + 1 < len(tokens):
                    j += 2
                    continue
                j += 1
            tokens = tokens[j:]
            continue
        if h in ("nohup", "time"):
            j = 1
            while j < len(tokens) and tokens[j].startswith("-"):
                if tokens[j] == "--":
                    j += 1
                    break
                j += 1
            tokens = tokens[j:]
            continue
        break
    return tokens, cur_cwd


def _unwrap_shell_wrapper_script(head_noext: str, tokens: list[str]) -> str:
    """If `tokens` invokes a shell wrapper (`pwsh -Command`, `bash -o ... -c`, `cmd /c"..."`), return its inner script string (R13 MEDIUM-1)."""
    if head_noext in ("pwsh", "powershell"):
        j = 1
        while j < len(tokens):
            low = tokens[j].lower()
            if low in ("-c", "-cmd") or (len(low) >= 4 and "-command".startswith(low)):
                if j + 1 < len(tokens):
                    return tokens[j + 1] if len(tokens) == j + 2 else " ".join(tokens[j + 1 :])
                return ""
            if low.startswith(("-c:", "-cmd:", "-command:")):
                return tokens[j].split(":", 1)[1]
            j += 1
        return ""
    if head_noext in ("bash", "sh", "zsh", "dash", "ksh"):
        j = 1
        while j < len(tokens):
            tok = tokens[j]
            if tok == "--":
                return ""
            if tok in ("-o", "+o", "-O", "+O", "--rcfile", "--init-file") and j + 1 < len(tokens):
                j += 2
                continue
            if tok == "-c" and j + 1 < len(tokens):
                return tokens[j + 1]
            if tok.startswith("-") and not tok.startswith("--") and "c" in tok[1:] and j + 1 < len(tokens):
                return tokens[j + 1]
            if tok.startswith(("-", "+")):
                j += 1
                continue
            return ""
        return ""
    if head_noext == "cmd":
        j = 1
        while j < len(tokens):
            tok = tokens[j]
            low = tok.lower()
            if low in ("/c", "/k"):
                if j + 1 < len(tokens):
                    return tokens[j + 1] if len(tokens) == j + 2 else " ".join(tokens[j + 1 :])
                return ""
            if low.startswith(("/c", "/k")) and len(tok) > 2:
                tail = tok[2:]
                return tail if len(tokens) == j + 1 else tail + " " + " ".join(tokens[j + 1 :])
            j += 1
        return ""
    return ""


def _fallback_matches_worktree_spec(
    specs: list[dict[str, Any]],
    wt_path: str,
    wt_branch: str,
) -> bool:
    """Strict per-invocation matching of a brand-new worktree against parsed `worktree add` specs (R12/R13).

    Matches ONLY against structured `git worktree add` specs (never `<commit-ish>` base refs or
    flags from unrelated commands like `Write-Host -Verbose` or `echo -b`), supports dynamic paths
    without a static parent dir (`"$(echo ../wt)"`, `"$WT"`) and dynamic branches (`-b "fix/$BR"`),
    and rejects branch-checked-out peer worktrees when the spec used `--detach`.
    """
    bname = os.path.basename(wt_path).lower()
    br_low = (wt_branch or "").lower()
    for spec in specs:
        if spec.get("detached") and br_low:
            continue
        spec_br = str(spec.get("branch") or "")
        if spec_br:
            if not _is_dynamic_token(spec_br):
                if br_low and br_low == spec_br.lower():
                    return True
                continue
            # Dynamic branch (e.g. `fix/$BR`): check any static prefix before the dynamic marker,
            # then fall through to path matching rather than short-circuit rejecting (R13 HIGH-3).
            dyn_idx = len(spec_br)
            for marker in ("__DYNAMIC__", "$", "%" if os.name == "nt" else ""):
                if marker:
                    pos = spec_br.find(marker)
                    if pos >= 0 and pos < dyn_idx:
                        dyn_idx = pos
            static_br_prefix = spec_br[:dyn_idx].lower()
            if static_br_prefix and not br_low.startswith(static_br_prefix):
                continue
        spec_path = str(spec.get("path") or "")
        raw_t = str(spec.get("raw_target") or "").replace("\\", "/").rstrip("/")
        if spec.get("is_dynamic"):
            raw_dir = raw_t.rsplit("/", 1)[0] if "/" in raw_t else ""
            if raw_dir and not _is_dynamic_token(raw_dir) and not spec.get("dyn_has_dotdot"):
                # Explicit static parent dir (e.g. `../$(echo sub/wt)` -> `..`): allow direct children
                # and nested descendants under that static dir (R14 HIGH-3).
                spec_parent = os.path.dirname(spec_path) if spec_path else ""
                if spec_parent and _path_is_inside_dir(wt_path, spec_parent):
                    return True
                continue
            # Dynamic target without a static parent dir (`"$(echo ../wt)"`, `"$WT"`, `"$DIR/$WT"`,
            # or dynamic subshell containing `..` traversal).
            if bname:
                return True
            continue
        tail = raw_t.rsplit("/", 1)[-1].lower() if raw_t else ""
        if bname and tail and bname == tail:
            return True
    return False


def _list_git_worktree_entries(main_root: str, timeout: float = 4.0) -> list[tuple[str, str]]:
    """Return [(resolved_abs_path, short_branch)] from `git worktree list --porcelain`."""
    if not main_root or not os.path.isdir(main_root):
        return []
    rc, out = _run_git(main_root, ["worktree", "list", "--porcelain"], timeout=timeout)
    if rc != 0:
        return []
    entries: list[tuple[str, str]] = []
    cur_wt = ""
    cur_br = ""
    for raw_ln in out.decode("utf-8", "replace").splitlines():
        ln = raw_ln.strip()
        if not ln:
            if cur_wt:
                entries.append((_resolve_abs(cur_wt), cur_br))
            cur_wt = ""
            cur_br = ""
        elif ln.startswith("worktree "):
            cur_wt = ln[len("worktree ") :].strip()
        elif ln.startswith("branch "):
            br = ln[len("branch ") :].strip()
            if br.startswith("refs/heads/"):
                br = br[len("refs/heads/") :]
            cur_br = br
    if cur_wt:
        entries.append((_resolve_abs(cur_wt), cur_br))
    return entries


def _parse_worktree_add_specs(cmd: str, cwd: str, _depth: int = 0) -> list[dict[str, Any]]:
    """Extract [{path, raw_target, branch, detached, has_trailing_cmd, has_trailing_seg, is_dynamic}] from `git worktree add` commands (R12/R13)."""
    if not cmd or "worktree" not in cmd.lower() or _depth > 3:
        return []
    found: list[dict[str, Any]] = []
    cur_cwd = cwd or ""
    prev_cwd = ""
    active_stack = ""
    cwd_stacks: dict[str, list[str]] = {}
    subshell_frames: list[tuple[str, str, str, dict[str, list[str]]]] = []
    segments = _split_shell_segments_with_groups(cmd)
    _GROUP_MARKERS = ("(", ")", "$(", "`(", "`)")
    has_cmd_sub = any(s in ("$(", "`(") for s in segments)
    for seg_idx, seg in enumerate(segments):
        if seg in ("(", "$(", "`("):
            subshell_frames.append((cur_cwd, prev_cwd, active_stack, {k: list(v) for k, v in cwd_stacks.items()}))
            continue
        if seg in (")", "`)"):
            if subshell_frames:
                cur_cwd, prev_cwd, active_stack, cwd_stacks = subshell_frames.pop()
            continue
        try:
            tokens = _split_shell_tokens(seg)
        except ValueError:
            tokens = seg.split()
        if not tokens:
            continue
        tokens, seg_cwd = _strip_command_prefixes(tokens, cur_cwd)
        if not tokens:
            continue
        head_tok = os.path.basename(tokens[0]).lower()
        head_noext = head_tok[:-4] if head_tok.endswith(".exe") else head_tok

        # Unwrap nested shell wrappers (`pwsh -Command`, `bash -o ... -c`, `cmd /c`) cleanly with `seg_cwd` (R12/R13).
        inner_script = _unwrap_shell_wrapper_script(head_noext, tokens)
        if inner_script:
            outer_trailing_seg = any(s not in _GROUP_MARKERS for s in segments[seg_idx + 1 :])
            for inner_spec in _parse_worktree_add_specs(inner_script, seg_cwd, _depth=_depth + 1):
                if outer_trailing_seg or has_cmd_sub:
                    inner_spec["has_trailing_cmd"] = True
                if outer_trailing_seg:
                    inner_spec["has_trailing_seg"] = True
                found.append(inner_spec)
            continue

        # Track working directory shifts within compound commands (cd / Set-Location / Push-Location / Pop-Location; R9/R10/R11).
        if head_noext in ("pop-location", "popd"):
            stack_name = active_stack
            j = 1
            while j < len(tokens):
                arg = tokens[j]
                low_a = arg.lower()
                if low_a == "-stackname" and j + 1 < len(tokens):
                    stack_name = tokens[j + 1].lower()
                    j += 2
                    continue
                if low_a.startswith("-stackname:"):
                    stack_name = arg.split(":", 1)[1].lower()
                    j += 1
                    continue
                j += 1
            st = cwd_stacks.get(stack_name)
            if st:
                prev_cwd = cur_cwd
                cur_cwd = st.pop()
            continue
        if head_noext in ("cd", "chdir", "set-location", "sl", "push-location", "pushd"):
            is_push = head_noext in ("push-location", "pushd")
            explicit_stack: str | None = None
            target_dir = ""
            j = 1
            while j < len(tokens):
                arg = tokens[j]
                low_a = arg.lower()
                if low_a == "-stackname" and j + 1 < len(tokens):
                    explicit_stack = tokens[j + 1].lower()
                    j += 2
                    continue
                if low_a.startswith("-stackname:"):
                    explicit_stack = arg.split(":", 1)[1].lower()
                    j += 1
                    continue
                if low_a in ("-path", "-literalpath") and j + 1 < len(tokens):
                    target_dir = tokens[j + 1]
                    j += 2
                    continue
                if low_a.startswith(("-path:", "-literalpath:")):
                    target_dir = arg.split(":", 1)[1]
                    j += 1
                    continue
                if arg == "--" and j + 1 < len(tokens):
                    if not target_dir:
                        target_dir = tokens[j + 1]
                    break
                if arg == "-":
                    if not target_dir:
                        target_dir = "-"
                    j += 1
                    continue
                if arg.startswith("-") or low_a == "/d":
                    j += 1
                    continue
                if not target_dir:
                    target_dir = arg
                j += 1
            if not is_push and explicit_stack is not None:
                # PowerShell `Set-Location -StackName <name>` switches the active default stack (R11 MEDIUM-1).
                active_stack = explicit_stack
            stack_name = explicit_stack if explicit_stack is not None else active_stack
            if target_dir == "-":
                if is_push:
                    cwd_stacks.setdefault(stack_name, []).append(cur_cwd)
                if prev_cwd:
                    cur_cwd, prev_cwd = prev_cwd, cur_cwd
            elif target_dir:
                if is_push:
                    cwd_stacks.setdefault(stack_name, []).append(cur_cwd)
                prev_cwd = cur_cwd
                cur_cwd = _resolve_abs(target_dir, cur_cwd)
            elif is_push:
                # No-arg Push-Location / pushd pushes current directory onto stack without changing cur_cwd (R10 HIGH-1).
                cwd_stacks.setdefault(stack_name, []).append(cur_cwd)
            continue

        if head_noext != "git":
            continue

        git_cwd = seg_cwd
        i = 1
        sub = ""
        while i < len(tokens):
            t = tokens[i]
            if t == "-C" and i + 1 < len(tokens):
                git_cwd = _resolve_abs(tokens[i + 1], git_cwd)
                i += 2
                continue
            if t.startswith("-C") and len(t) > 2:
                git_cwd = _resolve_abs(t[2:], git_cwd)
                i += 1
                continue
            if t in ("-c", "--git-dir", "--work-tree", "--namespace", "--config-env", "--attr-source", "--super-prefix") and i + 1 < len(tokens):
                i += 2
                continue
            if t.startswith("-"):
                i += 1
                continue
            sub = t.lower()
            i += 1
            break

        if sub != "worktree" or i >= len(tokens) or tokens[i].lower() != "add":
            continue
        i += 1

        # Parse `git worktree add [options] <path> [<commit-ish>]`.
        target_raw = ""
        branch_name = ""
        is_detached = False
        while i < len(tokens):
            t = tokens[i]
            if t == "--":
                if i + 1 < len(tokens):
                    target_raw = tokens[i + 1]
                break
            if t.startswith("-") and not t.startswith("--") and len(t) >= 2:
                # Parse short option clusters (e.g. `-b fix/x`, `-fb fix/x`, `-qb fix/x`, `-qfBfix/x`, `-d`; R8/R13).
                consumed_next = False
                for c_idx, ch in enumerate(t[1:]):
                    if ch == "d":
                        is_detached = True
                    elif ch in ("b", "B"):
                        rest = t[1 + c_idx + 1 :]
                        if rest:
                            branch_name = rest
                        elif i + 1 < len(tokens):
                            branch_name = tokens[i + 1]
                            consumed_next = True
                        break
                i += 2 if consumed_next else 1
                continue
            low_t = t.lower()
            if low_t == "--detach":
                is_detached = True
                i += 1
                continue
            if len(low_t) >= 5 and "--reason".startswith(low_t) and i + 1 < len(tokens):
                i += 2
                continue
            if t.startswith("-"):
                i += 1
                continue
            target_raw = t
            break

        if target_raw:
            is_dyn = _is_dynamic_token(target_raw)
            resolved = _resolve_abs(target_raw, git_cwd)
            if resolved:
                # Phase 1: skip ONLY the synthetic `$(...)` / `` `(...) `` subshells attached directly
                # to THIS segment (stop before any closing `)` / `` `) `` of an enclosing group; R14 MEDIUM-1).
                dyn_has_dotdot = False
                k_scan = seg_idx + 1
                while k_scan < len(segments) and segments[k_scan] in ("$(", "`("):
                    depth_g = 1
                    k_scan += 1
                    while k_scan < len(segments) and depth_g > 0:
                        if ".." in segments[k_scan]:
                            dyn_has_dotdot = True
                        if segments[k_scan] in ("(", "$(", "`("):
                            depth_g += 1
                        elif segments[k_scan] in (")", "`)"):
                            depth_g -= 1
                        k_scan += 1
                # Phase 2: any non-marker segment after Phase 1 (including sibling `$(...)` groups) is trailing!
                has_trailing_seg = any(s not in _GROUP_MARKERS for s in segments[k_scan:])
                has_trailing = has_trailing_seg or has_cmd_sub or is_dyn
                found.append(
                    {
                        "path": resolved,
                        "raw_target": target_raw,
                        "branch": branch_name,
                        "detached": is_detached,
                        "has_trailing_cmd": has_trailing,
                        "has_trailing_seg": has_trailing_seg,
                        "is_dynamic": is_dyn,
                        "dyn_has_dotdot": dyn_has_dotdot,
                    }
                )
    return found


def _get_pending_wt(pending_map: dict[str, dict[str, str]], wt_root: str) -> dict[str, str]:
    """Case-insensitive / Windows-safe lookup for pending worktree code dictionaries."""
    if not isinstance(pending_map, dict) or not wt_root:
        return {}
    wt_cmp = _norm_compare(wt_root)
    res = pending_map.get(wt_cmp)
    if isinstance(res, dict) and res:
        return res
    raw = pending_map.get(wt_root)
    if isinstance(raw, dict) and raw:
        return raw
    return {}


def _pop_pending_wt(pending_map: dict[str, dict[str, str]], wt_root: str) -> None:
    if not isinstance(pending_map, dict) or not wt_root:
        return
    pending_map.pop(_norm_compare(wt_root), None)
    pending_map.pop(wt_root, None)


def _parse_worktree_add_paths(cmd: str, cwd: str) -> list[str]:
    """Extract resolved unique worktree target path(s) from `git worktree add` commands."""
    seen: set[str] = set()
    out: list[str] = []
    for spec in _parse_worktree_add_specs(cmd, cwd):
        p = spec["path"]
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _git_current_branch(repo_root: str, timeout: float = 4.0) -> str:
    if not repo_root or not os.path.isdir(repo_root):
        return ""
    rc, out = _run_git(repo_root, ["symbolic-ref", "--short", "HEAD"], timeout=timeout)
    if rc != 0:
        return ""
    return out.decode("utf-8", "replace").strip()


def _diff_branch_in_main_repo(
    main_root: str,
    base_head: str,
    branch_name: str,
    settings: dict[str, Any],
    artifact_dir: str,
    key_prefix: str,
    branch_reflog_count: int = -1,
    branch_reflog_prefix_sha: str = "",
    timeout: float = 4.0,
) -> dict[str, str]:
    """If a deleted worktree's branch still exists in main_repo, return its changed non-doc code files."""
    if not main_root or not os.path.isdir(main_root) or not base_head or not branch_name:
        return {}
    ref = f"refs/heads/{branch_name}"
    rc_v, out_v = _run_git(main_root, ["rev-parse", "--verify", ref], timeout=timeout)
    if rc_v == -1:
        # Fail closed on transient git timeout/error (R10 MEDIUM-1).
        return {_norm_posix(f"{key_prefix}/__git_verification_failed__"): "__UNVERIFIED__"}
    if rc_v != 0:
        return {}
    tip = out_v.decode("utf-8", "replace").strip()
    if not tip:
        return {}
    flagged: dict[str, str] = {}
    if tip != base_head:
        rc_d, out_d = _run_git(main_root, ["diff", "--name-only", "-z", base_head, tip], timeout=timeout)
        if rc_d != 0:
            # Fail closed on transient git diff failure (R7 MEDIUM-2).
            return {_norm_posix(f"{key_prefix}/__git_verification_failed__"): "__UNVERIFIED__"}
        for rel in sorted(set(_parse_nul_paths(out_d))):
            if is_ignored_path(rel, settings, artifact_dir, base_dir=main_root) or is_doc_file(rel, settings):
                continue
            rc_h, out_h = _run_git(main_root, ["rev-parse", f"{tip}:{rel}"], timeout=timeout)
            blob_id = out_h.decode("utf-8", "replace").strip() if rc_h == 0 else tip
            flagged[_norm_posix(f"{key_prefix}/{rel}")] = f"gitblob:{blob_id}"
    if branch_reflog_count >= 0:
        audit_code, audit_ok = _audit_pre_pass_reflog_delta(
            main_root,
            ref,
            base_head,
            tip,
            branch_reflog_count,
            settings,
            artifact_dir,
            lambda rel: _norm_posix(f"{key_prefix}/{rel}"),
            expected_prefix_sha=branch_reflog_prefix_sha,
            timeout=timeout,
        )
        if not audit_ok:
            flagged[_norm_posix(f"{key_prefix}/__git_verification_failed__")] = "__UNVERIFIED__"
        else:
            for k, v in audit_code.items():
                if k not in flagged:
                    flagged[k] = v
    return flagged


def _snapshot_new_worktree_baseline(
    wt_root: str,
    settings: dict[str, Any],
    artifact_dir: str,
    timeout: float = 4.0,
) -> dict[str, Any]:
    """Snapshot a worktree freshly created by `git worktree add`.

    Pins `head` to the oldest per-worktree HEAD reflog entry and sets `dirty_hashes = {}`
    so even a compound command (`git worktree add ... && edit && git commit`) cannot fold
    brand-new edits or commits into the worktree baseline.
    """
    snap = snapshot_git_baseline(wt_root, settings, artifact_dir, timeout=timeout)
    if not snap.get("repo_root"):
        return snap
    snap["dirty_hashes"] = {}
    snap["branch"] = _git_current_branch(snap["repo_root"], timeout=timeout)
    rc, out = _run_git(snap["repo_root"], ["reflog", "--format=%H%x09%gs", "HEAD"], timeout=timeout)
    if rc == 0:
        lines = [ln for ln in out.decode("utf-8", "replace").splitlines() if ln.strip()]
        if lines:
            oldest_sha = lines[-1].split("\t", 1)[0].strip()
            if oldest_sha:
                snap["head"] = oldest_sha
                init_count = 0
                for ln in reversed(lines):
                    parts = ln.split("\t", 1)
                    sha = parts[0].strip()
                    subj = parts[1].strip().lower() if len(parts) > 1 else ""
                    if sha == oldest_sha and (subj == "" or subj == "reset: moving to head"):
                        init_count += 1
                    else:
                        break
                snap["reflog_count"] = max(1, init_count)
                pref = _reflog_prefix_digest(snap["repo_root"], "HEAD", snap["reflog_count"], timeout=timeout)
                snap["reflog_prefix_sha"] = "" if pref == "__ERROR__" else pref
    brc = -1
    b_pref = ""
    if snap.get("branch"):
        ref = f"refs/heads/{snap['branch']}"
        rc_b, out_b = _run_git(snap["repo_root"], ["reflog", "--format=%H%x09%gs", ref], timeout=timeout)
        if rc_b == 0:
            blines = [ln for ln in out_b.decode("utf-8", "replace").splitlines() if ln.strip()]
            if blines:
                if snap.get("head") and blines[-1].split("\t", 1)[0].strip() == snap["head"]:
                    brc = 1
                else:
                    brc = len(blines)
                bp = _reflog_prefix_digest(snap["repo_root"], ref, brc, timeout=timeout)
                b_pref = "" if bp == "__ERROR__" else bp
    snap["branch_reflog_count"] = brc
    snap["branch_reflog_prefix_sha"] = b_pref
    return snap


def _get_step_map(state: dict[str, Any], key: str) -> dict[str, int]:
    """Return {wt_cmp: step_int} from state[key] (backwards-compatible with legacy list[str])."""
    raw = state.get(key)
    if isinstance(raw, dict):
        out: dict[str, int] = {}
        for k, v in raw.items():
            if isinstance(k, str) and k:
                out[k] = v if isinstance(v, int) and not isinstance(v, bool) else -1
        return out
    if isinstance(raw, list):
        return {str(k): -1 for k in raw if isinstance(k, str) and k}
    return {}


def _get_clean_removed_map(state: dict[str, Any]) -> dict[str, int]:
    """Return {wt_cmp: retired_step} (backwards-compatible with legacy list[str])."""
    return _get_step_map(state, "cleanly_removed_worktrees")


def _register_tracked_worktree(
    state: dict[str, Any],
    wt_cand: str,
    settings: dict[str, Any],
    artifact_dir: str,
    *,
    from_add: bool = False,
    branch_hint: str = "",
    has_trailing_cmd: bool = False,
    exclude_abs_file: str = "",
    main_root: str = "",
    active_seal: dict[str, Any] | None = None,
    event_step: int = -1,
    live_add: bool = False,
    timeout: float = 4.0,
) -> bool:
    """Register a non-main git worktree owned/touched by this agent into state['tracked_worktrees']."""
    if not wt_cand:
        return False
    if not main_root:
        main_root = str((state.get("baseline") or {}).get("repo_root") or "")

    # Always un-retire wt_cmp whenever a live/new `git worktree add` targets this path (R4/R5 HIGH-1).
    clean_removed = _get_clean_removed_map(state)
    wt_cand_cmp = _norm_compare(_resolve_abs(wt_cand))
    was_cleanly_removed = wt_cand_cmp in clean_removed
    if from_add and was_cleanly_removed:
        clean_removed.pop(wt_cand_cmp, None)
        state["cleanly_removed_worktrees"] = clean_removed

    # Fail-closed guard (HIGH-2 Case A + R4 HIGH-1 reused-path): worktree created AND removed within one command before PASS.
    if not os.path.isdir(wt_cand):
        if not from_add:
            return False
        wt_abs = _resolve_abs(wt_cand)
        wt_cmp = _norm_compare(wt_abs)
        if main_root and _norm_compare(main_root) == wt_cmp:
            return False
        if active_seal and not was_cleanly_removed:
            for sealed_k, sealed_v in (active_seal.get("worktree_seals") or {}).items():
                s_root = str((sealed_v or {}).get("repo_root") or sealed_k)
                if s_root and _norm_compare(s_root) == wt_cmp and os.path.isdir(s_root):
                    return False
        base_head = str((state.get("baseline") or {}).get("head") or "")
        branch_changes = _diff_branch_in_main_repo(
            main_root, base_head, branch_hint, settings, artifact_dir, wt_abs, timeout=timeout
        )
        if branch_changes:
            state.setdefault("tracked_worktrees", {})[wt_abs] = {
                "repo_root": wt_abs,
                "head": base_head,
                "branch": branch_hint,
                "dirty_hashes": {},
                "git_ok": True,
                "created_step": int(event_step),
            }
            state.setdefault("pending_worktree_code", {}).setdefault(wt_cmp, {}).update(branch_changes)
            return True
        if has_trailing_cmd:
            state.setdefault("tracked_worktrees", {})[wt_abs] = {
                "repo_root": wt_abs,
                "head": base_head,
                "branch": branch_hint,
                "dirty_hashes": {},
                "git_ok": True,
                "created_step": int(event_step),
            }
            state.setdefault("pending_worktree_code", {}).setdefault(wt_cmp, {})[
                _norm_posix(f"{wt_abs}/__worktree_removed_before_pass__")
            ] = "__UNVERIFIED__"
            return True
        return False

    wt_root = git_repo_root(wt_cand, timeout=timeout)
    if not wt_root:
        return False
    wt_root_abs = _resolve_abs(wt_root)
    wt_cmp = _norm_compare(wt_root_abs)

    if from_add and wt_cmp in clean_removed:
        was_cleanly_removed = True
        clean_removed.pop(wt_cmp, None)
        state["cleanly_removed_worktrees"] = clean_removed

    if main_root and _norm_compare(main_root) == wt_cmp:
        return False

    tracked: dict[str, Any] = state.setdefault("tracked_worktrees", {})
    existing_tracked_key = ""
    for existing_k in tracked.keys():
        if _norm_compare(existing_k) == wt_cmp:
            existing_tracked_key = existing_k
            break
    if existing_tracked_key:
        if from_add and was_cleanly_removed:
            # Reused pre-PASS worktree path after prior clean removal -> replace stale entry cleanly.
            tracked.pop(existing_tracked_key, None)
        elif from_add:
            old_snap = tracked.get(existing_tracked_key) or {}
            old_created = old_snap.get("created_step", -1)
            old_created_int = old_created if isinstance(old_created, int) and not isinstance(old_created, bool) else -1
            if not live_add and old_created_int >= 0 and event_step >= 0 and int(event_step) <= old_created_int:
                # Historical transcript replay of the same `git worktree add` already registered.
                return False
            # R6 HIGH-1 (POC B): `git worktree add` superseded an UN-RETIRED tracked worktree at the
            # exact same path (e.g. `edit + commit + push + merge + remove + branch -D + worktree add`).
            # Audit old branch / preserve pending mutations and store into non-clearable superseded latch!
            tracked.pop(existing_tracked_key, None)
            pending_wt = state.setdefault("pending_worktree_code", {})
            old_changes = dict(_get_pending_wt(pending_wt, existing_tracked_key))
            old_brc_raw = old_snap.get("branch_reflog_count", -1)
            old_brc = old_brc_raw if isinstance(old_brc_raw, int) and not isinstance(old_brc_raw, bool) else -1
            old_main_root = _resolve_wt_main_root(old_snap, main_root, timeout=timeout)
            old_changes.update(
                _diff_branch_in_main_repo(
                    old_main_root,
                    str(old_snap.get("head") or ""),
                    str(old_snap.get("branch") or ""),
                    settings,
                    artifact_dir,
                    existing_tracked_key,
                    branch_reflog_count=old_brc,
                    branch_reflog_prefix_sha=str(old_snap.get("branch_reflog_prefix_sha") or ""),
                    timeout=timeout,
                )
            )
            superseded = state.setdefault("superseded_worktree_code", {})
            if old_changes:
                superseded.setdefault(wt_cmp, {}).update(old_changes)
            else:
                superseded.setdefault(wt_cmp, {})[
                    _norm_posix(f"{existing_tracked_key}/__worktree_removed_before_pass__")
                ] = "__UNVERIFIED__"
            _pop_pending_wt(pending_wt, existing_tracked_key)
        else:
            return False

    if active_seal and not (from_add and was_cleanly_removed):
        for sealed_k, sealed_v in (active_seal.get("worktree_seals") or {}).items():
            s_root = str((sealed_v or {}).get("repo_root") or sealed_k)
            if s_root and _norm_compare(s_root) == wt_cmp:
                if not from_add:
                    return False
                # R5 HIGH-2 / R6 HIGH-1: `git worktree add` superseded an UN-RETIRED sealed worktree path in
                # the same command (e.g. `edit + commit + push + remove + re-add` at the exact same path).
                # Audit the old sealed worktree and latch into non-clearable superseded_worktree_code!
                wt_prefix = _resolve_abs(s_root)
                wt_reviewed = _reviewed_rel_for_repo(active_seal, sealed_v or {})
                brc_raw = (sealed_v or {}).get("branch_reflog_count", -1)
                brc = brc_raw if isinstance(brc_raw, int) and not isinstance(brc_raw, bool) else -1
                old_branch_changes = dict(_get_pending_wt(state.get("pending_sealed_worktree_code") or {}, wt_prefix))
                sealed_main_root = _resolve_wt_main_root(sealed_v, main_root, timeout=timeout)
                old_branch_changes.update(
                    _diff_sealed_branch_in_main_repo(
                        sealed_main_root,
                        str((sealed_v or {}).get("head") or ""),
                        str((sealed_v or {}).get("branch") or ""),
                        wt_reviewed,
                        settings,
                        artifact_dir,
                        wt_prefix,
                        branch_reflog_count=brc,
                        branch_reflog_prefix_sha=str((sealed_v or {}).get("branch_reflog_prefix_sha") or ""),
                        timeout=timeout,
                    )
                )
                superseded = state.setdefault("superseded_worktree_code", {})
                if old_branch_changes:
                    superseded.setdefault(wt_cmp, {}).update(old_branch_changes)
                else:
                    superseded.setdefault(wt_cmp, {})[
                        _norm_posix(f"{wt_prefix}/__worktree_removed_before_pass__")
                    ] = "__UNVERIFIED__"
                break

    if from_add:
        snap = _snapshot_new_worktree_baseline(wt_root_abs, settings, artifact_dir, timeout=timeout)
        if branch_hint and not snap.get("branch"):
            snap["branch"] = branch_hint
    else:
        snap = snapshot_git_baseline(wt_root_abs, settings, artifact_dir, timeout=timeout)
        wt_br = _git_current_branch(wt_root_abs, timeout=timeout)
        snap["branch"] = wt_br
        brc = git_ref_reflog_count(wt_root_abs, f"refs/heads/{wt_br}", timeout=timeout) if wt_br else -1
        snap["branch_reflog_count"] = brc
        bp = _reflog_prefix_digest(wt_root_abs, f"refs/heads/{wt_br}", brc, timeout=timeout) if (wt_br and brc > 0) else ""
        snap["branch_reflog_prefix_sha"] = "" if bp == "__ERROR__" else bp
        if exclude_abs_file and snap.get("dirty_hashes"):
            try:
                rel = _norm_posix(os.path.relpath(_resolve_abs(exclude_abs_file), wt_root_abs))
                snap["dirty_hashes"].pop(rel, None)
            except Exception:
                pass

    if not snap.get("repo_root") or not snap.get("git_ok"):
        return False
    snap["created_step"] = int(event_step)
    tracked[wt_root_abs] = snap
    return True


def _sync_tracked_worktrees_from_scan(
    state: dict[str, Any],
    scan: dict[str, Any],
    cwd: str,
    settings: dict[str, Any],
    artifact_dir: str,
    active_seal: dict[str, Any] | None = None,
    timeout: float = 4.0,
) -> bool:
    """Ensure worktrees created via `git worktree add` in the transcript are registered.

    Skips historical `worktree_add_events` at or before a worktree's clean-retirement watermark
    so transcript replays never un-retire or falsely supersede cleanly reused paths (R5/R7 HIGH-1).
    """
    changed = False
    seal_step = _strict_nonneg_int((active_seal or {}).get("reply_step"))
    min_step = seal_step if seal_step is not None else -1
    main_root = str((state.get("baseline") or {}).get("repo_root") or "")
    clean_removed = _get_clean_removed_map(state)
    watermarks = _get_step_map(state, "worktree_retired_watermarks")
    # Snapshot pre-scan created_step map once BEFORE iterating so same-command repeats in a
    # transcript-only scan (missed PostToolUse) still fire live_add=True on the 2nd add (R8 MEDIUM-1).
    initial_created_by_wt: dict[str, int] = {}
    for ex_k, ex_snap in (state.get("tracked_worktrees") or {}).items():
        raw_c = (ex_snap or {}).get("created_step", -1)
        if isinstance(raw_c, int) and not isinstance(raw_c, bool):
            initial_created_by_wt[_norm_compare(ex_k)] = raw_c
    resolved_dyn_steps = {
        int(s) for s in (state.get("dynamic_fallback_resolved_steps") or []) if isinstance(s, int) and not isinstance(s, bool)
    }
    seen_in_planner_step: set[tuple[int, str]] = set()
    for item in scan.get("worktree_add_events") or []:
        if len(item) >= 6:
            planner_step, result_step, wt_cand, branch_hint, has_trailing_cmd, is_dynamic = item[:6]
        else:
            planner_step, result_step, wt_cand, branch_hint, has_trailing_cmd = item[:5]
            is_dynamic = False
        p_step = int(planner_step)
        r_step = int(result_step)
        if p_step <= min_step:
            continue
        if is_dynamic and (r_step in resolved_dyn_steps or p_step in resolved_dyn_steps):
            continue
        wt_cmp = _norm_compare(_resolve_abs(wt_cand))
        if wt_cmp in clean_removed:
            retired_step = clean_removed[wt_cmp]
            if retired_step < 0 or max(p_step, r_step) <= retired_step:
                continue
        if wt_cmp in watermarks and max(p_step, r_step) <= watermarks[wt_cmp]:
            continue
        same_cmd_key = (p_step, wt_cmp)
        is_repeat_same_cmd = same_cmd_key in seen_in_planner_step
        seen_in_planner_step.add(same_cmd_key)
        pre_scan_created = initial_created_by_wt.get(wt_cmp, -1)
        trigger_live_add = is_repeat_same_cmd and (pre_scan_created < 0 or p_step > pre_scan_created)
        if _register_tracked_worktree(
            state,
            wt_cand,
            settings,
            artifact_dir,
            from_add=True,
            branch_hint=branch_hint,
            has_trailing_cmd=bool(has_trailing_cmd),
            main_root=main_root,
            active_seal=active_seal,
            event_step=p_step,
            live_add=trigger_live_add,
            timeout=timeout,
        ):
            changed = True
    return changed


def _check_git_repo_pre_pass(
    repo_snap: dict[str, Any],
    settings: dict[str, Any],
    artifact_dir: str,
    key_prefix: str = "",
    git_timeout: float = 8.0,
    ignore_external_head_move: bool = False,
) -> tuple[dict[str, str], list[str], bool]:
    """Check one git repo or tracked worktree for unreviewed code changes before PASS.

    Clean remote fast-forward pulls (`git pull --ff-only`, `git merge --ff-only origin/...`)
    advancing HEAD without local commits are ignored so concurrent peer PR merges on a shared
    main checkout (e.g. `dev`/`master`) never pollute another agent's review scope.
    """
    repo_root = str(repo_snap.get("repo_root") or "")
    if not repo_root or not os.path.isdir(repo_root):
        return {}, [], False

    base_head = str(repo_snap.get("head") or "")
    base_reflog_raw = repo_snap.get("reflog_count", -1)
    base_reflog_count = (
        base_reflog_raw
        if isinstance(base_reflog_raw, int) and not isinstance(base_reflog_raw, bool)
        else -1
    )
    base_dirty: dict[str, str] = repo_snap.get("dirty_hashes") or {}
    base_prefix_sha = str(repo_snap.get("reflog_prefix_sha") or "")
    root_path = Path(repo_root)

    if not ignore_external_head_move and not _verify_repo_identity(repo_root, repo_snap, timeout=git_timeout):
        return {}, [], False

    rc_head, out_head = _run_git(repo_root, ["rev-parse", "HEAD"], timeout=git_timeout)
    if rc_head == -1 or (base_head and rc_head != 0):
        return {}, [], False
    cur_head = out_head.decode("utf-8", "replace").strip() if rc_head == 0 else ""

    diff_from_base: set[str] = set()
    rc_d = 0
    if not ignore_external_head_move:
        if base_head:
            if cur_head and cur_head != base_head:
                clean_ff_pull = _is_clean_remote_ff_pull(
                    repo_root,
                    base_head,
                    cur_head,
                    pass_reflog_count=base_reflog_count,
                    timeout=git_timeout,
                )
                if not clean_ff_pull:
                    rc_d, out_d = _run_git(
                        repo_root,
                        ["diff", "--name-only", "-z", base_head, cur_head],
                        timeout=git_timeout,
                    )
                    if rc_d == 0:
                        diff_from_base = set(_parse_nul_paths(out_d))
        else:
            # Handle unborn repo where the first commit was created during this turn.
            if cur_head:
                rc_d, out_d = _run_git(
                    repo_root,
                    ["diff", "--name-only", "-z", EMPTY_TREE_SHA, cur_head],
                    timeout=git_timeout,
                )
                if rc_d == 0:
                    diff_from_base = set(_parse_nul_paths(out_d))

    rc_st, out_st = _run_git(
        repo_root, ["status", "--porcelain=v1", "-z", "-uall"], timeout=git_timeout
    )
    cur_dirty = set(_parse_porcelain_z(out_st)) if rc_st == 0 else set()
    git_ok = (rc_st == 0) and (rc_d == 0)
    if not git_ok:
        return {}, [], False

    def _fmt_key(rel: str) -> str:
        return _norm_posix(f"{key_prefix}/{rel}") if key_prefix else rel

    changed_code: dict[str, str] = {}
    changed_docs: list[str] = []
    candidates = diff_from_base | cur_dirty | set(base_dirty.keys())
    for rel in sorted(candidates):
        if is_ignored_path(rel, settings, artifact_dir, base_dir=repo_root):
            continue
        cur_hash = file_sha256(root_path / rel)
        if rel in base_dirty:
            if cur_hash == base_dirty[rel]:
                continue
        else:
            if rel not in diff_from_base and rel not in cur_dirty:
                continue

        k = _fmt_key(rel)
        if is_doc_file(rel, settings):
            changed_docs.append(k)
        else:
            changed_code[k] = cur_hash

    # Reflog-delta & prefix-digest audit (R6 HIGH-3 / R7 HIGH-2): catch hidden commits/merges even if HEAD
    # was reset back to base_head OR reflog was replaced/padded.
    if not ignore_external_head_move and base_head and base_reflog_count >= 0:
        audit_code, audit_ok = _audit_pre_pass_reflog_delta(
            repo_root,
            "HEAD",
            base_head,
            cur_head,
            base_reflog_count,
            settings,
            artifact_dir,
            _fmt_key,
            expected_prefix_sha=base_prefix_sha,
            timeout=git_timeout,
        )
        if not audit_ok:
            return {}, [], False
        for k, v in audit_code.items():
            if k not in changed_code:
                changed_code[k] = v

    return changed_code, changed_docs, True


def _refresh_pending_worktree_code(
    state: dict[str, Any],
    settings: dict[str, Any],
    artifact_dir: str,
    active_seal: dict[str, Any] | None = None,
    cmd_line: str = "",
    step_idx: int = -1,
    timeout: float = 4.0,
) -> None:
    """Latch non-doc changes inside tracked worktrees so pre-PASS deletion cannot erase them."""
    tracked: dict[str, Any] = state.get("tracked_worktrees") or {}
    if not tracked:
        return
    main_root = str((state.get("baseline") or {}).get("repo_root") or "")
    pending: dict[str, dict[str, str]] = state.setdefault("pending_worktree_code", {})
    clean_removed = _get_clean_removed_map(state)
    watermarks = _get_step_map(state, "worktree_retired_watermarks")
    for wt_root_abs, wt_snap in sorted(tracked.items()):
        wt_cmp = _norm_compare(wt_root_abs)
        if not os.path.isdir(wt_root_abs):
            # Worktree disappeared before PASS!
            # 1. Preserve any previously latched unreviewed code.
            if _get_pending_wt(pending, wt_root_abs):
                continue
            # 2. Check if its branch still exists in main_repo with new commits.
            brc_raw = (wt_snap or {}).get("branch_reflog_count", -1)
            brc = brc_raw if isinstance(brc_raw, int) and not isinstance(brc_raw, bool) else -1
            wt_main_root = _resolve_wt_main_root(wt_snap, main_root, timeout=timeout)
            branch_changes = _diff_branch_in_main_repo(
                wt_main_root,
                str((wt_snap or {}).get("head") or ""),
                str((wt_snap or {}).get("branch") or ""),
                settings,
                artifact_dir,
                wt_root_abs,
                branch_reflog_count=brc,
                branch_reflog_prefix_sha=str((wt_snap or {}).get("branch_reflog_prefix_sha") or ""),
                timeout=timeout,
            )
            if branch_changes:
                pending[wt_cmp] = branch_changes
                continue
            # 3. Never retroactively poison a worktree already cleanly retired on a prior cleanup command (R3/R5 HIGH-1).
            if wt_cmp in clean_removed:
                continue
            if cmd_line and _is_pure_cleanup_worktree_remove_cmd(cmd_line):
                retired_s = max(clean_removed.get(wt_cmp, -1), int(step_idx))
                clean_removed[wt_cmp] = retired_s
                watermarks[wt_cmp] = max(watermarks.get(wt_cmp, -1), retired_s)
                continue
            # 4. Fail closed if disappeared during a compound/non-cleanup command
            # (prevents `edit && commit && push && git worktree remove` in one run_command).
            if cmd_line:
                pending[wt_cmp] = {
                    _norm_posix(f"{wt_root_abs}/__worktree_removed_before_pass__"): "__UNVERIFIED__"
                }
            continue
        # Directory exists again (or still exists) -> ensure it is not marked cleanly removed (R4 HIGH-1).
        clean_removed.pop(wt_cmp, None)
        wt_code, _wt_docs, wt_ok = _check_git_repo_pre_pass(
            wt_snap,
            settings,
            artifact_dir,
            key_prefix=wt_root_abs,
            git_timeout=timeout,
            ignore_external_head_move=False,
        )
        if wt_ok:
            if wt_code:
                pending[wt_cmp] = wt_code
            else:
                _pop_pending_wt(pending, wt_root_abs)
        elif not _get_pending_wt(pending, wt_root_abs):
            # Fail closed on identity/reflog tampering or git failure so subsequent removal cannot erase it (R7 HIGH-2).
            pending[wt_cmp] = {
                _norm_posix(f"{wt_root_abs}/__git_verification_failed__"): "__UNVERIFIED__"
            }
    state["cleanly_removed_worktrees"] = clean_removed
    state["worktree_retired_watermarks"] = watermarks


def _diff_sealed_branch_in_main_repo(
    main_root: str,
    pass_head: str,
    branch_name: str,
    reviewed_rel_hashes: dict[str, str],
    settings: dict[str, Any],
    artifact_dir: str,
    key_prefix: str,
    branch_reflog_count: int = -1,
    branch_reflog_prefix_sha: str = "",
    timeout: float = 4.0,
) -> dict[str, str]:
    """Check if a deleted sealed worktree's branch has unreviewed post-PASS commits in main_repo."""
    if not main_root or not os.path.isdir(main_root) or not pass_head or not branch_name:
        return {}
    ref = f"refs/heads/{branch_name}"
    rc_v, out_v = _run_git(main_root, ["rev-parse", "--verify", ref], timeout=timeout)
    if rc_v == -1:
        # Fail closed on transient git timeout/error (R10 MEDIUM-1).
        return {_norm_posix(f"{key_prefix}/__git_verification_failed__"): "__UNVERIFIED__"}
    if rc_v != 0:
        return {}
    tip = out_v.decode("utf-8", "replace").strip()
    if not tip:
        return {}
    flagged: dict[str, str] = {}
    if tip != pass_head:
        diff_base = _effective_rebase_diff_base(
            main_root,
            ref,
            pass_head,
            tip,
            reviewed_rel_hashes,
            settings,
            artifact_dir,
            pass_reflog_count=branch_reflog_count,
            timeout=timeout,
        )
        rc_d, out_d = _run_git(main_root, ["diff", "--name-only", "-z", diff_base, tip], timeout=timeout)
        if rc_d != 0:
            # Fail closed on transient git diff failure (R7 MEDIUM-2).
            return {_norm_posix(f"{key_prefix}/__git_verification_failed__"): "__UNVERIFIED__"}
        pre_turn_pr_files = (
            _pre_pass_pr_files(main_root, pass_head, diff_base, timeout=timeout)
            if diff_base != pass_head
            else set()
        )
        if pre_turn_pr_files is None:
            return {_norm_posix(f"{key_prefix}/__git_verification_failed__"): "__UNVERIFIED__"}

        def _check_rel_at_tip(rel: str) -> None:
            if is_ignored_path(rel, settings, artifact_dir, base_dir=main_root) or is_doc_file(rel, settings):
                return
            rc_b, out_b = _run_git(main_root, ["show", f"{tip}:{rel}"], timeout=timeout)
            if rc_b == 0:
                blob_sha = hashlib.sha256(out_b).hexdigest()
                expected = reviewed_rel_hashes.get(rel)
                if expected is not None:
                    if blob_sha == expected:
                        return
                    if os.name == "nt" and b"\r\n" not in out_b:
                        if hashlib.sha256(out_b.replace(b"\n", b"\r\n")).hexdigest() == expected:
                            return
                elif (
                    pre_turn_pr_files
                    and rel in pre_turn_pr_files
                    and _blob_matches_rev(main_root, tip, pass_head, rel, timeout=timeout)
                ):
                    return
                flagged[_norm_posix(f"{key_prefix}/{rel}")] = blob_sha
            elif rc_b == -1:
                flagged[_norm_posix(f"{key_prefix}/__git_verification_failed__")] = "__UNVERIFIED__"
            else:
                if reviewed_rel_hashes.get(rel) == "__DELETED__":
                    return
                if (
                    pre_turn_pr_files
                    and rel in pre_turn_pr_files
                    and _blob_matches_rev(main_root, tip, pass_head, rel, timeout=timeout)
                ):
                    return
                flagged[_norm_posix(f"{key_prefix}/{rel}")] = "__DELETED__"

        for rel in sorted(set(_parse_nul_paths(out_d))):
            _check_rel_at_tip(rel)

        # Anti-bypass invariant (R3 HIGH-3 / R8 HIGH-3): when rebased onto remote `onto_sha` (diff_base != pass_head),
        # verify EVERY reviewed file AND every pre-turn PR file still matches its pre-rebase content at `tip`.
        if diff_base != pass_head:
            for rel in sorted(reviewed_rel_hashes.keys()):
                _check_rel_at_tip(rel)
            for rel in sorted(pre_turn_pr_files):
                if rel not in reviewed_rel_hashes:
                    _check_rel_at_tip(rel)

    # Reflog-delta & prefix-digest audit on branch ref (R6 HIGH-3 / R7 HIGH-2).
    if branch_reflog_count >= 0:
        audit_code, audit_ok = _audit_post_pass_reflog_delta(
            main_root,
            ref,
            pass_head,
            tip,
            branch_reflog_count,
            reviewed_rel_hashes,
            settings,
            artifact_dir,
            lambda rel: _norm_posix(f"{key_prefix}/{rel}"),
            expected_prefix_sha=branch_reflog_prefix_sha,
            timeout=timeout,
        )
        if not audit_ok:
            flagged[_norm_posix(f"{key_prefix}/__git_verification_failed__")] = "__UNVERIFIED__"
        else:
            for k, v in audit_code.items():
                if k not in flagged:
                    flagged[k] = v

    return flagged


def _refresh_pending_sealed_worktree_code(
    state: dict[str, Any],
    active_seal: dict[str, Any] | None,
    settings: dict[str, Any],
    artifact_dir: str,
    cmd_line: str = "",
    step_idx: int = -1,
    timeout: float = 4.0,
) -> None:
    """Monitor already-sealed worktrees post-PASS so shell edit + remove cannot evade Stop."""
    if not isinstance(active_seal, dict):
        return
    wt_seals = active_seal.get("worktree_seals") or {}
    if not wt_seals:
        return
    main_root = str(
        (active_seal.get("main_repo") or {}).get("repo_root")
        or (state.get("baseline") or {}).get("repo_root")
        or ""
    )
    pending_sealed: dict[str, dict[str, str]] = state.setdefault("pending_sealed_worktree_code", {})
    clean_removed = _get_clean_removed_map(state)
    watermarks = _get_step_map(state, "worktree_retired_watermarks")
    tracked_cmps = {_norm_compare(k) for k in (state.get("tracked_worktrees") or {}).keys()}
    for wt_key, wt_seal in sorted(wt_seals.items()):
        wt_root = str((wt_seal or {}).get("repo_root") or wt_key)
        if not wt_root:
            continue
        wt_prefix = _resolve_abs(wt_root)
        wt_cmp = _norm_compare(wt_prefix)
        if wt_cmp in tracked_cmps:
            # Path has been reused by a newer post-PASS tracked worktree (owned by tracked_worktrees).
            continue
        wt_reviewed = _reviewed_rel_for_repo(active_seal, wt_seal or {})
        if os.path.isdir(wt_prefix):
            clean_removed.pop(wt_cmp, None)
            wt_code, _wt_docs, wt_ok = _check_git_repo_post_pass(
                wt_seal or {}, wt_reviewed, settings, artifact_dir, key_prefix=wt_prefix, git_timeout=timeout
            )
            if wt_ok:
                if wt_code:
                    pending_sealed[wt_cmp] = wt_code
                else:
                    _pop_pending_wt(pending_sealed, wt_prefix)
            elif not _get_pending_wt(pending_sealed, wt_prefix):
                pending_sealed[wt_cmp] = {
                    _norm_posix(f"{wt_prefix}/__git_verification_failed__"): "__UNVERIFIED__"
                }
        else:
            # Sealed worktree was removed!
            # 1. Preserve any previously latched post-PASS mutations.
            if _get_pending_wt(pending_sealed, wt_prefix):
                continue
            # 2. Check if its branch still exists in main_repo with unreviewed post-PASS commits.
            brc_raw = (wt_seal or {}).get("branch_reflog_count", -1)
            brc = brc_raw if isinstance(brc_raw, int) and not isinstance(brc_raw, bool) else -1
            wt_main_root = _resolve_wt_main_root(wt_seal, main_root, timeout=timeout)
            branch_changes = _diff_sealed_branch_in_main_repo(
                wt_main_root,
                str((wt_seal or {}).get("head") or ""),
                str((wt_seal or {}).get("branch") or ""),
                wt_reviewed,
                settings,
                artifact_dir,
                wt_prefix,
                branch_reflog_count=brc,
                branch_reflog_prefix_sha=str((wt_seal or {}).get("branch_reflog_prefix_sha") or ""),
                timeout=timeout,
            )
            if branch_changes:
                pending_sealed[wt_cmp] = branch_changes
                continue
            # 3. Never retroactively poison a worktree already cleanly retired on a prior cleanup command (R3/R5 HIGH-1).
            if wt_cmp in clean_removed:
                continue
            if cmd_line and _is_pure_cleanup_worktree_remove_cmd(cmd_line):
                retired_s = max(clean_removed.get(wt_cmp, -1), int(step_idx))
                clean_removed[wt_cmp] = retired_s
                watermarks[wt_cmp] = max(watermarks.get(wt_cmp, -1), retired_s)
                continue
            # 4. Fail closed if removed during a non-cleanup mutating command
            # (prevents `echo evil > wt/x.py && git commit && git push && git worktree remove wt`).
            if cmd_line:
                pending_sealed[wt_cmp] = {
                    _norm_posix(f"{wt_prefix}/__worktree_removed_before_pass__"): "__UNVERIFIED__"
                }
    state["cleanly_removed_worktrees"] = clean_removed
    state["worktree_retired_watermarks"] = watermarks


def compute_active_code_changes(
    cwd: str,
    state: dict[str, Any],
    scan: dict[str, Any],
    settings: dict[str, Any],
    artifact_dir: str,
    git_timeout: float = 8.0,
) -> dict[str, Any]:
    """Compute unreviewed code changes: full turn diff before PASS, or post-PASS delta after PASS."""
    seal = _get_valid_pass_seal(state, scan)
    _sync_tracked_worktrees_from_scan(
        state, scan, cwd, settings, artifact_dir, active_seal=seal, timeout=min(git_timeout, 4.0)
    )
    if seal is None:
        if _is_turn_provably_readonly(state, scan):
            return {
                "code_files": [],
                "doc_files": [],
                "code_hashes": {},
                "fingerprint": "",
                "git_ok": True,
                "sealed": False,
            }
        res = compute_code_changes(
            cwd,
            state,
            settings,
            artifact_dir,
            extra_edit_paths=scan.get("edit_paths") or [],
            git_timeout=git_timeout,
            ignore_external_head_move=_ignore_external_head_move(state, scan),
        )
        res["sealed"] = False
        return res

    post_code: dict[str, str] = {}
    post_docs: list[str] = []
    all_git_ok = True

    main_seal = seal.get("main_repo") or {}
    main_root = str(main_seal.get("repo_root") or "")
    main_reviewed = _reviewed_rel_for_repo(seal, main_seal)
    main_code, main_docs, main_ok = _check_git_repo_post_pass(
        main_seal, main_reviewed, settings, artifact_dir, key_prefix="", git_timeout=git_timeout
    )
    post_code.update(main_code)
    post_docs.extend(main_docs)
    if not main_ok:
        all_git_ok = False
        post_code.update(_fallback_disk_check_failed_repo(main_seal, main_reviewed, key_prefix=""))

    main_root_cmp = _norm_compare(main_root) if main_root else ""
    tracked_wt_cmps: set[str] = {_norm_compare(k) for k in (state.get("tracked_worktrees") or {}).keys()}
    wt_root_by_cmp: dict[str, str] = {}
    pending_sealed: dict[str, dict[str, str]] = state.get("pending_sealed_worktree_code") or {}
    for wt_key, wt_seal in sorted((seal.get("worktree_seals") or {}).items()):
        wt_root = str((wt_seal or {}).get("repo_root") or wt_key)
        if main_root_cmp and _norm_compare(wt_root) == main_root_cmp:
            continue
        wt_prefix = _resolve_abs(wt_root)
        wt_cmp = _norm_compare(wt_prefix)
        wt_root_by_cmp[wt_cmp] = wt_prefix
        if wt_cmp in tracked_wt_cmps:
            # Path was reused by a newer post-PASS tracked worktree; preserve any old latched sealed
            # mutations, and let the tracked_worktrees loop below evaluate the new worktree.
            latched_s = _get_pending_wt(pending_sealed, wt_prefix)
            if latched_s:
                post_code.update(latched_s)
            continue
        wt_reviewed = _reviewed_rel_for_repo(seal, wt_seal or {})
        if os.path.isdir(wt_prefix):
            wt_code, wt_docs, wt_ok = _check_git_repo_post_pass(
                wt_seal or {}, wt_reviewed, settings, artifact_dir, key_prefix=wt_prefix, git_timeout=git_timeout
            )
            post_code.update(wt_code)
            post_docs.extend(wt_docs)
            if not wt_ok:
                all_git_ok = False
                post_code.update(_fallback_disk_check_failed_repo(wt_seal or {}, wt_reviewed, key_prefix=wt_prefix))
        else:
            # Sealed worktree was removed: surface any latched post-PASS mutations or unreviewed branch diff.
            latched_s = _get_pending_wt(pending_sealed, wt_prefix)
            if latched_s:
                post_code.update(latched_s)
            else:
                brc_raw = (wt_seal or {}).get("branch_reflog_count", -1)
                brc = brc_raw if isinstance(brc_raw, int) and not isinstance(brc_raw, bool) else -1
                wt_main_root = _resolve_wt_main_root(wt_seal, main_root, timeout=git_timeout)
                post_code.update(
                    _diff_sealed_branch_in_main_repo(
                        wt_main_root,
                        str((wt_seal or {}).get("head") or ""),
                        str((wt_seal or {}).get("branch") or ""),
                        wt_reviewed,
                        settings,
                        artifact_dir,
                        wt_prefix,
                        branch_reflog_count=brc,
                        branch_reflog_prefix_sha=str((wt_seal or {}).get("branch_reflog_prefix_sha") or ""),
                        timeout=git_timeout,
                    )
                )

    # Any NEW worktrees created/touched AFTER PASS (including reused paths after clean removal; R4 HIGH-1).
    pending_wt: dict[str, dict[str, str]] = state.get("pending_worktree_code") or {}
    for wt_root_abs, wt_snap in sorted((state.get("tracked_worktrees") or {}).items()):
        wt_cmp = _norm_compare(wt_root_abs)
        if main_root_cmp and wt_cmp == main_root_cmp:
            continue
        wt_root_by_cmp[wt_cmp] = wt_root_abs
        if os.path.isdir(wt_root_abs):
            wt_code, wt_docs, wt_ok = _check_git_repo_pre_pass(
                wt_snap, settings, artifact_dir, key_prefix=wt_root_abs, git_timeout=git_timeout
            )
            if wt_ok:
                post_code.update(wt_code)
                post_docs.extend(wt_docs)
            else:
                all_git_ok = False
                latched = _get_pending_wt(pending_wt, wt_root_abs)
                if latched:
                    post_code.update(latched)
                else:
                    post_code[_norm_posix(f"{wt_root_abs}/__git_verification_failed__")] = "__UNVERIFIED__"
        else:
            # Post-PASS worktree deleted BEFORE its own PASS seal -> retain latched code or branch diff.
            latched = _get_pending_wt(pending_wt, wt_root_abs)
            if latched:
                post_code.update(latched)
            else:
                brc_raw = (wt_snap or {}).get("branch_reflog_count", -1)
                brc = brc_raw if isinstance(brc_raw, int) and not isinstance(brc_raw, bool) else -1
                wt_main_root = _resolve_wt_main_root(wt_snap, main_root, timeout=git_timeout)
                post_code.update(
                    _diff_branch_in_main_repo(
                        wt_main_root,
                        str((wt_snap or {}).get("head") or ""),
                        str((wt_snap or {}).get("branch") or ""),
                        settings,
                        artifact_dir,
                        wt_root_abs,
                        branch_reflog_count=brc,
                        branch_reflog_prefix_sha=str((wt_snap or {}).get("branch_reflog_prefix_sha") or ""),
                        timeout=git_timeout,
                    )
                )

    # Non-clearable superseded worktree latches (R5 HIGH-2 / R6 HIGH-1 POC B).
    for sup_map in (state.get("superseded_worktree_code") or {}).values():
        if isinstance(sup_map, dict):
            post_code.update(sup_map)

    # Non-git files reviewed at PASS: detect post-PASS shell edits OR deletions.
    for abs_p, reviewed_hash in sorted((seal.get("non_git_hashes") or {}).items()):
        if is_ignored_path(abs_p, settings, artifact_dir, base_dir=cwd):
            continue
        cur_hash = file_sha256(Path(abs_p))
        if cur_hash != reviewed_hash:
            post_code[_norm_posix(abs_p)] = cur_hash

    # Any new write_file / edit_file occurring AFTER the PASS verdict ALWAYS re-arms the gate.
    seal_reply_step = _strict_nonneg_int(seal.get("reply_step"))
    if seal_reply_step is None:
        seal_reply_step = -1
    post_edit_paths: dict[str, str] = {}
    for raw_p in list((state.get("tool_edits") or {}).keys()) + [
        p for step, p in (scan.get("edit_events") or []) if int(step) > seal_reply_step
    ]:
        abs_p = _resolve_abs(raw_p, cwd)
        if not abs_p:
            continue
        cmp_k = abs_p.lower() if os.name == "nt" else abs_p
        post_edit_paths[cmp_k] = abs_p

    known_wt_roots = sorted(
        {
            _resolve_abs(r)
            for r in (
                list(wt_root_by_cmp.values())
                + [k for k in (state.get("tracked_worktrees") or {}).keys() if k]
            )
            if r
        },
        key=len,
        reverse=True,
    )
    repo_cache: dict[str, str] = {}
    for _cmp_k, abs_p in sorted(post_edit_paths.items()):
        if _is_gate_state_path(abs_p, cwd) or (
            bool(artifact_dir) and _path_is_inside_dir(abs_p, _resolve_abs(artifact_dir))
        ):
            continue
        matched_wt_root = ""
        for wt_r in known_wt_roots:
            if _path_is_inside_dir(abs_p, wt_r):
                matched_wt_root = wt_r
                break
        file_repo = matched_wt_root or _git_root_for_file(abs_p, repo_cache, timeout=git_timeout)
        if is_ignored_path(abs_p, settings, artifact_dir, base_dir=file_repo or cwd):
            continue
        file_repo_cmp = _norm_compare(file_repo) if file_repo else ""
        if main_root_cmp and file_repo_cmp == main_root_cmp:
            key = _norm_posix(os.path.relpath(abs_p, _resolve_abs(main_root)))
        elif file_repo_cmp and file_repo_cmp in wt_root_by_cmp:
            canon_wt = wt_root_by_cmp[file_repo_cmp]
            key = _norm_posix(f"{canon_wt}/{os.path.relpath(abs_p, canon_wt)}")
        else:
            key = _norm_posix(abs_p)
        if is_doc_file(abs_p, settings):
            if key not in post_docs:
                post_docs.append(key)
        else:
            post_code[key] = file_sha256(Path(abs_p))

    if not post_code:
        fingerprint = ""
    else:
        payload = json.dumps(post_code, sort_keys=True, separators=(",", ":")).encode("utf-8")
        fingerprint = "sha256:" + hashlib.sha256(payload).hexdigest()[:16]

    return {
        "code_files": sorted(post_code.keys()),
        "doc_files": sorted(set(post_docs)),
        "code_hashes": post_code,
        "fingerprint": fingerprint,
        "git_ok": all_git_ok,
        "sealed": True,
    }


def compute_code_changes(
    cwd: str,
    state: dict[str, Any],
    settings: dict[str, Any],
    artifact_dir: str,
    extra_edit_paths: list[str] | None = None,
    git_timeout: float = 8.0,
    ignore_external_head_move: bool = False,
) -> dict[str, Any]:
    """Return changed non-doc code files, docs-only files, and deterministic fingerprint."""
    baseline = state.get("baseline") or {}
    repo_root = baseline.get("repo_root") or git_repo_root(cwd, timeout=git_timeout)
    main_snap = dict(baseline)
    if repo_root and not main_snap.get("repo_root"):
        main_snap["repo_root"] = repo_root

    changed_code: dict[str, str] = {}
    changed_docs: list[str] = []
    main_git_ok = True

    if repo_root and os.path.isdir(repo_root):
        m_code, m_docs, main_git_ok = _check_git_repo_pre_pass(
            main_snap,
            settings,
            artifact_dir,
            key_prefix="",
            git_timeout=git_timeout,
            ignore_external_head_move=ignore_external_head_move,
        )
        if main_git_ok:
            changed_code.update(m_code)
            changed_docs.extend(m_docs)
        else:
            # Fail closed on transient git failures in a known git repo (HIGH-3).
            changed_code["__git_verification_failed__"] = "__UNVERIFIED__"
    else:
        main_git_ok = not bool(repo_root)
        if not main_git_ok:
            changed_code["__git_verification_failed__"] = "__UNVERIFIED__"

    # Check all tracked worktrees owned/touched by this agent (first-class multi-agent isolation).
    repo_root_cmp = _norm_compare(repo_root) if repo_root else ""
    checked_wt_cmps: set[str] = set()
    tracked_wt_roots: list[tuple[str, str]] = []
    all_wt_git_ok = True
    pending_wt: dict[str, dict[str, str]] = state.get("pending_worktree_code") or {}
    for wt_root_abs, wt_snap in sorted((state.get("tracked_worktrees") or {}).items()):
        wt_cmp = _norm_compare(wt_root_abs)
        if repo_root_cmp and wt_cmp == repo_root_cmp:
            continue
        tracked_wt_roots.append((wt_root_abs, wt_cmp))
        if os.path.isdir(wt_root_abs):
            wt_code, wt_docs, wt_ok = _check_git_repo_pre_pass(
                wt_snap,
                settings,
                artifact_dir,
                key_prefix=wt_root_abs,
                git_timeout=git_timeout,
                ignore_external_head_move=False,
            )
            if wt_ok:
                checked_wt_cmps.add(wt_cmp)
                changed_code.update(wt_code)
                changed_docs.extend(wt_docs)
            else:
                all_wt_git_ok = False
                latched = _get_pending_wt(pending_wt, wt_root_abs)
                if latched:
                    changed_code.update(latched)
                else:
                    changed_code[_norm_posix(f"{wt_root_abs}/__git_verification_failed__")] = "__UNVERIFIED__"
        else:
            # Worktree deleted BEFORE PASS -> retain any latched unreviewed code hashes or branch diff!
            latched = _get_pending_wt(pending_wt, wt_root_abs)
            if latched:
                changed_code.update(latched)
            else:
                brc_raw = (wt_snap or {}).get("branch_reflog_count", -1)
                brc = brc_raw if isinstance(brc_raw, int) and not isinstance(brc_raw, bool) else -1
                wt_main_root = _resolve_wt_main_root(wt_snap, repo_root, timeout=git_timeout)
                changed_code.update(
                    _diff_branch_in_main_repo(
                        wt_main_root,
                        str((wt_snap or {}).get("head") or ""),
                        str((wt_snap or {}).get("branch") or ""),
                        settings,
                        artifact_dir,
                        wt_root_abs,
                        branch_reflog_count=brc,
                        branch_reflog_prefix_sha=str((wt_snap or {}).get("branch_reflog_prefix_sha") or ""),
                        timeout=git_timeout,
                    )
                )

    # Non-clearable superseded worktree latches (R6 HIGH-1 POC B).
    for sup_map in (state.get("superseded_worktree_code") or {}).values():
        if isinstance(sup_map, dict):
            changed_code.update(sup_map)

    # Merge tool-tracked + transcript-tracked edits for non-git files, deleted worktrees,
    # or repos where git verification failed.
    all_direct_paths: dict[str, str] = {}
    for raw_path in list((state.get("tool_edits") or {}).keys()) + list(extra_edit_paths or []):
        abs_p = _resolve_abs(raw_path, cwd)
        if not abs_p:
            continue
        cmp_k = abs_p.lower() if os.name == "nt" else abs_p
        all_direct_paths[cmp_k] = abs_p

    tracked_wt_roots.sort(key=lambda item: len(item[0]), reverse=True)
    repo_cache: dict[str, str] = {}
    for _cmp_k, abs_p in sorted(all_direct_paths.items()):
        if _is_gate_state_path(abs_p, cwd) or (
            bool(artifact_dir) and _path_is_inside_dir(abs_p, _resolve_abs(artifact_dir))
        ):
            continue
        # Check tracked worktrees BEFORE _git_root_for_file so a deleted nested worktree
        # (e.g. main_repo/.worktrees/pr99/...) never walks up into main_repo and gets dropped (HIGH-1).
        matched_tracked_wt_root = ""
        matched_tracked_wt_cmp = ""
        for wt_root_abs, wt_cmp in tracked_wt_roots:
            if _path_is_inside_dir(abs_p, wt_root_abs):
                matched_tracked_wt_root = wt_root_abs
                matched_tracked_wt_cmp = wt_cmp
                break
        if matched_tracked_wt_cmp:
            if matched_tracked_wt_cmp in checked_wt_cmps:
                continue
            if is_ignored_path(abs_p, settings, artifact_dir, base_dir=matched_tracked_wt_root):
                continue
        else:
            file_repo = _git_root_for_file(abs_p, repo_cache, timeout=git_timeout)
            if is_ignored_path(abs_p, settings, artifact_dir, base_dir=file_repo or cwd):
                continue
            file_repo_cmp = _norm_compare(file_repo) if file_repo else ""
            if main_git_ok and repo_root_cmp and file_repo_cmp == repo_root_cmp:
                continue
            if file_repo_cmp and file_repo_cmp in checked_wt_cmps:
                continue
        cur_hash = file_sha256(Path(abs_p))
        norm_key = _norm_posix(abs_p)
        if is_doc_file(abs_p, settings):
            if norm_key not in changed_docs:
                changed_docs.append(norm_key)
        else:
            changed_code[norm_key] = cur_hash

    if not changed_code:
        fingerprint = ""
    else:
        payload = json.dumps(changed_code, sort_keys=True, separators=(",", ":")).encode("utf-8")
        fingerprint = "sha256:" + hashlib.sha256(payload).hexdigest()[:16]

    return {
        "code_files": sorted(changed_code.keys()),
        "doc_files": sorted(set(changed_docs)),
        "code_hashes": changed_code,
        "fingerprint": fingerprint,
        "git_ok": main_git_ok and all_wt_git_ok,
    }


def _preferred_transcript_path(transcript_path: str) -> str:
    if not transcript_path:
        return ""
    full_path = Path(transcript_path).with_name("transcript_full.jsonl")
    if full_path.is_file():
        return str(full_path)
    return transcript_path


def _load_full_step_content(transcript_path: str, step_index: int) -> str | None:
    full_path = Path(transcript_path).with_name("transcript_full.jsonl")
    if not full_path.is_file():
        return None
    idx_re = re.compile(rf'"step_index"\s*:\s*{step_index}\b')
    try:
        with full_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not idx_re.search(line):
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("step_index") == step_index:
                    return str(obj.get("content") or "")
    except Exception:
        pass
    return None


def detect_agent_identity(transcript_path: str) -> tuple[bool, bool]:
    """Return (is_subagent, is_reviewer_subagent) from the opening transcript steps."""
    read_path = _preferred_transcript_path(transcript_path)
    if not read_path or not os.path.isfile(read_path):
        return False, False
    try:
        with open(read_path, "r", encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f):
                if idx >= 25:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    step = json.loads(line)
                except Exception:
                    continue
                src = step.get("source") or ""
                typ = step.get("type") or ""
                if src == "USER_EXPLICIT" and typ == "USER_INPUT":
                    return False, False
                if src == "SYSTEM" and typ == "SYSTEM_MESSAGE":
                    content = str(step.get("content") or "")
                    if "content" in (step.get("truncated_fields") or []):
                        full_c = _load_full_step_content(transcript_path, int(step.get("step_index", -1)))
                        if full_c:
                            content = full_c
                    if SUBAGENT_MSG_HEADER_RE.search(content):
                        is_rev = REVIEWER_SENTINEL in content
                        return True, is_rev
    except Exception:
        pass
    return False, False


def find_latest_user_turn(transcript_path: str) -> tuple[int, str]:
    """Return (step_index, content) of the latest USER_EXPLICIT USER_INPUT step."""
    read_path = _preferred_transcript_path(transcript_path)
    if not read_path or not os.path.isfile(read_path):
        return -1, ""
    latest_idx = -1
    latest_content = ""
    try:
        with open(read_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if "USER_EXPLICIT" not in line:
                    continue
                try:
                    step = json.loads(line)
                except Exception:
                    continue
                if step.get("source") == "USER_EXPLICIT" and step.get("type") == "USER_INPUT":
                    idx = int(step.get("step_index", -1))
                    if idx >= latest_idx:
                        latest_idx = idx
                        latest_content = str(step.get("content") or "")
    except Exception:
        pass
    return latest_idx, latest_content


_REVIEWER_LABEL_RE = re.compile(
    r"(?:^|[^a-z0-9])(review(?:ers?|ing|s)?|audit(?:ors?|ing|s)?|adversarial|hostile)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
_REVIEW_TASK_PROMPT_RE = re.compile(
    r"(?:"
    r"\b(?:perform|run|conduct|execute|do)\s+(?:a\s+|an\s+|the\s+)?(?:[\w-]+\s+){0,2}"
    r"(?:code|pr|pull\s+request|diff|adversarial|security|architecture|spec|standards|plan[- ]adherence)\s+(?:review|audit)\b|"
    r"(?:^|[\n\r.:;]\s*)(?:you\s+are|act\s+as)\s+(?:a\s+|an\s+)?(?:[\w-]+\s+){0,3}(?:reviewer|auditor)\b|"
    r"(?:^|[\n\r.:;]\s*)(?:please\s+)?(?:review|audit)\s+(?:the\s+|this\s+|these\s+|our\s+)?"
    r"(?:diff|pr|pull\s+request|code(?:\s+changes?)?|changes|patch|implementation|branch|commit)\b"
    r")",
    re.IGNORECASE,
)


def _is_blocked_lighter_model(model_str: str, settings: dict[str, Any]) -> bool:
    """Return True if model_str names a lighter/fast model tier forbidden for code reviews."""
    raw = (model_str or "").strip().lower()
    if not raw or raw in ("inherit", "default"):
        return False
    tokens = {t for t in re.split(r"[^a-z0-9]+", raw) if t}
    hyphen_norm = re.sub(r"[^a-z0-9]+", "-", raw).strip("-")
    compact_norm = re.sub(r"[^a-z0-9]+", "", raw)
    blocked_list = settings.get("reviewer_blocked_models")
    if not isinstance(blocked_list, list):
        blocked_list = DEFAULT_SETTINGS["reviewer_blocked_models"]
    for entry in blocked_list:
        if not isinstance(entry, str):
            continue
        pat = entry.strip().lower()
        if not pat:
            continue
        pat_tokens = [t for t in re.split(r"[^a-z0-9]+", pat) if t]
        if not pat_tokens:
            continue
        if len(pat_tokens) == 1:
            if pat_tokens[0] in tokens:
                return True
        else:
            pat_hyphen = "-".join(pat_tokens)
            pat_compact = "".join(pat_tokens)
            if (
                hyphen_norm == pat_hyphen
                or f"-{pat_hyphen}-" in f"-{hyphen_norm}-"
                or compact_norm == pat_compact
                or pat_compact in tokens
            ):
                return True
    return False


def _effective_reviewer_model(settings: dict[str, Any]) -> str:
    """Return configured reviewer_model, sanitizing forbidden lighter models back to 'inherit'."""
    model = str(settings.get("reviewer_model") or "inherit").strip() or "inherit"
    if settings.get("enforce_reviewer_model_tier", True) and _is_blocked_lighter_model(model, settings):
        return "inherit"
    return model


def _is_reviewer_invocation_shape(args: dict[str, Any], settings: dict[str, Any]) -> bool:
    """Require BOTH the reviewer sentinel (arming PreToolUse read-only guard) AND reviewer type/role."""
    type_name = _unquote_arg(args.get("TypeName") or args.get("typeName") or "").lower()
    role = _unquote_arg(args.get("Role") or args.get("role") or "").lower()
    prompt = _unquote_arg(args.get("Prompt") or args.get("prompt") or "")

    if REVIEWER_SENTINEL not in prompt:
        return False

    type_names = {t.lower() for t in settings.get("reviewer_type_names", [])}
    if type_name and type_name in type_names:
        return True
    for kw in settings.get("reviewer_role_keywords", []):
        if kw and kw.lower() in role:
            return True
    return False


def _is_reviewer_invocation(args: dict[str, Any], settings: dict[str, Any]) -> bool:
    """Require reviewer sentinel, reviewer type/role, and a non-blocked (Neon+) model tier."""
    if not _is_reviewer_invocation_shape(args, settings):
        return False
    if settings.get("enforce_reviewer_model_tier", True):
        model_arg = _unquote_arg(args.get("Model") or args.get("model") or "")
        if _is_blocked_lighter_model(model_arg, settings):
            return False
    return True


def _is_review_subagent_call(args: dict[str, Any], settings: dict[str, Any]) -> bool:
    """Return True if an invoke_subagent call targets any code/spec/adversarial review or audit."""
    type_name = _unquote_arg(args.get("TypeName") or args.get("typeName") or "").strip()
    role = _unquote_arg(args.get("Role") or args.get("role") or "").strip()
    prompt = _unquote_arg(args.get("Prompt") or args.get("prompt") or "")

    if REVIEWER_SENTINEL in prompt:
        return True
    type_low = type_name.lower()
    role_low = role.lower()
    type_names = {t.lower() for t in settings.get("reviewer_type_names", []) if isinstance(t, str) and t}
    if type_low and (type_low in type_names or _REVIEWER_LABEL_RE.search(type_low)):
        return True
    for kw in settings.get("reviewer_role_keywords", []):
        if isinstance(kw, str) and kw and kw.lower() in role_low:
            return True
    if role_low and _REVIEWER_LABEL_RE.search(role_low):
        return True
    if prompt and _REVIEW_TASK_PROMPT_RE.search(prompt[:600]):
        return True
    return False


def _is_review_swarm_call(args: dict[str, Any], settings: dict[str, Any]) -> bool:
    """Return True if a swarm add/model call targets a code/spec/adversarial reviewer worker."""
    action = _unquote_arg(args.get("action") or args.get("Action") or "").strip().lower()
    if action not in ("add", "model"):
        return False
    name = _unquote_arg(args.get("name") or args.get("Name") or "").strip().lower()
    brief = _unquote_arg(args.get("brief") or args.get("Brief") or "")
    type_names = {t.lower() for t in settings.get("reviewer_type_names", []) if isinstance(t, str) and t}
    if name and (name in type_names or _REVIEWER_LABEL_RE.search(name)):
        return True
    for kw in settings.get("reviewer_role_keywords", []):
        if isinstance(kw, str) and kw and kw.lower() in name:
            return True
    if action == "add" and brief:
        if REVIEWER_SENTINEL in brief or _REVIEW_TASK_PROMPT_RE.search(brief[:600]):
            return True
    return False


def _evaluate_pretool_model_tier(
    tool_name: str,
    args: dict[str, Any],
    eff_settings: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically deny spawning/switching reviewers onto lighter models (Hydrogen/flash/etc.)."""
    if not eff_settings.get("enabled", True) or not eff_settings.get("enforce_reviewer_model_tier", True):
        return {"decision": "allow"}

    if tool_name == "invoke_subagent":
        model_arg = _unquote_arg(args.get("Model") or args.get("model") or "")
        if _is_review_subagent_call(args, eff_settings) and _is_blocked_lighter_model(model_arg, eff_settings):
            rec_model = _effective_reviewer_model(eff_settings)
            return {
                "decision": "deny",
                "reason": (
                    f"[AGY-FORGE MODEL-TIER GUARD] Spawning a reviewer/auditor subagent on lighter model `{model_arg}` is strictly forbidden.\n"
                    "Policy:\n"
                    "- Code, diff, PR, spec, architecture, security, and adversarial reviews MUST run on Gemini 4 Neon at minimum "
                    "(or Gemini 4 Carbon / equivalent frontier reasoning tier).\n"
                    "- Lighter models (Hydrogen, `flash`, `flash_lite`, `haiku`, `mini`, `nano`) are strictly restricted to simple, mechanical tasks ONLY — "
                    "never reviewing complex code.\n"
                    "Required action:\n"
                    f"- Re-invoke this reviewer with `Model: \"{rec_model}\"` (when running on Neon/Carbon) or `Model: \"pro\"`."
                ),
            }
    elif tool_name == "swarm":
        model_arg = _unquote_arg(args.get("model") or args.get("Model") or "")
        if _is_review_swarm_call(args, eff_settings) and _is_blocked_lighter_model(model_arg, eff_settings):
            return {
                "decision": "deny",
                "reason": (
                    f"[AGY-FORGE MODEL-TIER GUARD] Assigning lighter model `{model_arg}` to a swarm reviewer/auditor worker is strictly forbidden.\n"
                    "Policy:\n"
                    "- Code, diff, PR, spec, architecture, security, and adversarial reviews MUST run on Gemini 4 Neon at minimum "
                    "(or Gemini 4 Carbon / equivalent frontier reasoning tier).\n"
                    "- Lighter models (Hydrogen, `flash`, `flash_lite`, `haiku`, `mini`, `nano`) are strictly restricted to simple, mechanical tasks ONLY — "
                    "never reviewing complex code.\n"
                    "Required action:\n"
                    "- Omit `model` (when the coordinator runs on Neon/Carbon) or explicitly pin at least `Gemini 4 Neon` (or `Gemini 4 Carbon`)."
                ),
            }
    return {"decision": "allow"}


def _strict_nonneg_int(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    if isinstance(val, str) and val.strip().isdigit():
        return int(val.strip())
    return None


def _parse_verdict_obj(obj: Any, settings: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    verdict = str(obj.get("verdict") or "").upper()
    counts = obj.get("counts")
    if verdict not in ("PASS", "FAIL") or not isinstance(counts, dict):
        return None
    high = _strict_nonneg_int(counts.get("high"))
    medium = _strict_nonneg_int(counts.get("medium"))
    low = _strict_nonneg_int(counts.get("low", 0))
    plan_gaps = _strict_nonneg_int(obj.get("plan_gaps"))
    if high is None or medium is None or low is None or plan_gaps is None:
        return None
    round_num = _strict_nonneg_int(obj.get("round", 0))
    fail_on_plan = bool(settings.get("fail_on_plan_gaps", True))
    passed = (
        verdict == "PASS"
        and high == 0
        and medium == 0
        and (not fail_on_plan or plan_gaps == 0)
    )
    raw_unrelated = obj.get("unrelated_issues")
    unrelated_issues: list[dict[str, str]] = []
    if isinstance(raw_unrelated, list):
        for item in raw_unrelated:
            if isinstance(item, dict):
                title = str(item.get("title") or "").strip()
                details = str(item.get("details") or "").strip()
                if title or details:
                    unrelated_issues.append(
                        {
                            "title": title or details[:80],
                            "severity": str(item.get("severity") or "LOW").upper(),
                            "location": str(item.get("location") or "").strip(),
                            "details": details,
                        }
                    )
            elif isinstance(item, str) and item.strip():
                unrelated_issues.append(
                    {
                        "title": item.strip(),
                        "severity": "LOW",
                        "location": "",
                        "details": "",
                    }
                )
    return {
        "verdict": verdict,
        "high": high,
        "medium": medium,
        "low": low,
        "plan_gaps": plan_gaps,
        "round": round_num if round_num is not None else 0,
        "plan_source": str(obj.get("plan_source") or ""),
        "unrelated_issues": unrelated_issues,
        "passed": passed,
    }


def _parse_verdict_from_text(text: str, settings: dict[str, Any]) -> dict[str, Any] | None:
    # Prefer dedicated adversarial-review-verdict fences; if any exist, ONLY evaluate
    # the last one so a malformed verdict never falls back to an earlier quoted example.
    named = VERDICT_NAMED_FENCE_RE.findall(text)
    if named:
        try:
            obj = json.loads(named[-1])
        except Exception:
            return None
        return _parse_verdict_obj(obj, settings)

    # Fallback only when zero adversarial-review-verdict fences are present.
    generic = VERDICT_JSON_FENCE_RE.findall(text)
    for raw_json in reversed(generic):
        try:
            obj = json.loads(raw_json)
        except Exception:
            continue
        parsed = _parse_verdict_obj(obj, settings)
        if parsed is not None:
            return parsed
    return None


def scan_transcript_reviews(
    transcript_path: str,
    turn_start_step: int,
    settings: dict[str, Any],
    artifact_dir: str,
    cwd: str = "",
) -> dict[str, Any]:
    """Extract verified reviewer subagent spawns, replies, verdicts, and confirmed code edit steps."""
    result: dict[str, Any] = {
        "last_code_edit_step": -1,
        "edit_paths": [],
        "all_edit_paths": [],
        "edit_events": [],  # list of (planner_step, abs_path)
        "worktree_add_events": [],  # list of (planner_step, result_step, resolved_wt_path, branch_hint, has_trailing_cmd, is_dynamic)
        "gh_events": [],  # list of verified DONE `gh` CLI invocations & extracted GitHub URLs
        "verified_commands": [],  # list of succeeding DONE `run_command` invocations
        "verified_mcp_calls": [],  # list of succeeding DONE MCP tool invocations
        "planner_responses": 0,
        "has_code_edit_tool": False,
        "has_non_readonly_command": False,
        "has_head_mutating_command": False,
        "reviewer_spawns": {},  # cid -> {"spawn_step": int, "result_step": int}
        "rejected_lighter_model_reviewers": [],  # list of {"step": int, "model": str}
        "verdicts": [],  # list of {reply_step, spawn_step, result_step, sender, ...parsed}
    }
    read_path = _preferred_transcript_path(transcript_path)
    if not read_path or not os.path.isfile(read_path):
        return result

    # Per-PLANNER_RESPONSE 1:1 positional queue: (planner_step, tool_name, payload).
    # Every tool call in PLANNER_RESPONSE pairs positionally with its GENERIC result step,
    # so failed/errored calls pop cleanly without desyncing subsequent calls.
    pending_tools: list[tuple[int, str, Any]] = []
    reviewer_spawns: dict[str, dict[str, int]] = {}
    edit_paths: list[str] = []
    all_edit_paths: list[str] = []
    edit_events: list[tuple[int, str]] = []
    worktree_add_events: list[tuple[int, int, str, str, bool, bool]] = []
    known_wt_dirs: list[str] = []
    known_wt_cmps: set[str] = set()
    scan_repo_cache: dict[str, str] = {}
    gh_events: list[dict[str, Any]] = []
    verified_commands: list[dict[str, Any]] = []
    verified_mcp_calls: list[dict[str, Any]] = []
    pending_bg_commands: dict[str, dict[str, Any]] = {}

    try:
        with open(read_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    step = json.loads(line)
                except Exception:
                    continue

                step_idx = int(step.get("step_index", -1))
                typ = step.get("type") or ""
                src = step.get("source") or ""

                if typ == "PLANNER_RESPONSE":
                    pending_tools = []
                    if step_idx >= turn_start_step:
                        result["planner_responses"] += 1
                    for tc in step.get("tool_calls") or []:
                        name = str(tc.get("name") or "")
                        args = tc.get("args") or {}
                        if step_idx >= turn_start_step and name in ("write_file", "edit_file"):
                            p = _unquote_arg(args.get("Path") or args.get("path") or "")
                            abs_p = _resolve_abs(p, cwd) if p else ""
                            is_internal = (
                                not abs_p
                                or _is_gate_state_path(abs_p, cwd)
                                or (bool(artifact_dir) and _path_is_inside_dir(abs_p, _resolve_abs(artifact_dir)))
                            )
                            if abs_p and not is_internal:
                                edit_base = ""
                                for wt_d in known_wt_dirs:
                                    if _path_is_inside_dir(abs_p, wt_d):
                                        edit_base = wt_d
                                        break
                                if not edit_base:
                                    edit_base = _git_root_for_file(abs_p, scan_repo_cache, timeout=2.0) or cwd
                                is_code = (
                                    not is_ignored_path(abs_p, settings, artifact_dir, base_dir=edit_base)
                                    and not is_doc_file(abs_p, settings)
                                )
                                pending_tools.append((step_idx, name, (abs_p, is_code)))
                            else:
                                pending_tools.append((step_idx, name, None))
                        elif step_idx >= turn_start_step and name == "run_command":
                            cmd_line = _unquote_arg(args.get("CommandLine") or args.get("commandLine") or "")
                            is_ro, could_head = _classify_run_command(cmd_line)
                            if not is_ro:
                                result["has_non_readonly_command"] = True
                            if could_head:
                                result["has_head_mutating_command"] = True
                            wt_specs = _parse_worktree_add_specs(cmd_line, cwd)
                            gh_info = _extract_gh_command_info(cmd_line)
                            payload_rc = (
                                {"cmd": cmd_line, "wt_specs": wt_specs, "gh_info": gh_info}
                                if (cmd_line or wt_specs or gh_info)
                                else None
                            )
                            pending_tools.append((step_idx, name, payload_rc))
                        elif name == "invoke_subagent":
                            is_shape = _is_reviewer_invocation_shape(args, settings)
                            is_rev = _is_reviewer_invocation(args, settings)
                            if step_idx >= turn_start_step and is_shape and not is_rev:
                                bad_model = _unquote_arg(args.get("Model") or args.get("model") or "")
                                result["rejected_lighter_model_reviewers"].append(
                                    {"step": step_idx, "model": bad_model}
                                )
                            pending_tools.append((step_idx, name, is_rev))
                        elif step_idx >= turn_start_step and (
                            name == "call_mcp_tool" or (name and name not in _BUILTIN_NON_MCP_TOOLS)
                        ):
                            if name == "call_mcp_tool":
                                srv = _unquote_arg(args.get("ServerName") or args.get("serverName") or "")
                                t_nm = _unquote_arg(args.get("ToolName") or args.get("toolName") or "")
                            elif name.startswith("mcp__") and "__" in name[5:]:
                                srv, t_nm = name[5:].split("__", 1)
                            else:
                                srv = ""
                                t_nm = name
                            pending_tools.append(
                                (step_idx, "__mcp__", {"server": srv, "tool": t_nm} if t_nm else None)
                            )
                        else:
                            pending_tools.append((step_idx, name, None))

                elif typ == "GENERIC":
                    content = str(step.get("content") or "")
                    status = str(step.get("status") or "").upper()

                    if pending_tools:
                        t_planner_step, t_name, t_payload = pending_tools.pop(0)
                        if (
                            t_name in ("write_file", "edit_file")
                            and t_payload
                            and status == "DONE"
                        ):
                            ep_abs, ep_is_code = t_payload
                            all_edit_paths.append(ep_abs)
                            if ep_is_code:
                                result["last_code_edit_step"] = max(
                                    result["last_code_edit_step"], t_planner_step
                                )
                                result["has_code_edit_tool"] = True
                                edit_paths.append(ep_abs)
                                edit_events.append((t_planner_step, ep_abs))
                        elif t_name == "run_command" and t_payload:
                            for spec in (t_payload.get("wt_specs") or []):
                                worktree_add_events.append(
                                    (
                                        t_planner_step,
                                        step_idx,
                                        spec["path"],
                                        spec.get("branch", ""),
                                        bool(spec.get("has_trailing_cmd")),
                                        bool(spec.get("is_dynamic")),
                                    )
                                )
                                if spec.get("path") and not spec.get("is_dynamic"):
                                    wt_d_abs = _resolve_abs(str(spec["path"]), cwd)
                                    wt_d_cmp = _norm_compare(wt_d_abs)
                                    if wt_d_abs and wt_d_cmp not in known_wt_cmps:
                                        known_wt_cmps.add(wt_d_cmp)
                                        known_wt_dirs.append(wt_d_abs)
                                        known_wt_dirs.sort(key=len, reverse=True)
                            gh_info = t_payload.get("gh_info")
                            cmd_str = str(t_payload.get("cmd") or "")
                            if status == "DONE":
                                out_text = content
                                if gh_info and "content" in (step.get("truncated_fields") or []):
                                    full_gh = _load_full_step_content(transcript_path, step_idx)
                                    if full_gh:
                                        out_text = full_gh
                                bg_m = BG_TASK_ID_RE.search(out_text)
                                if bg_m:
                                    # Backgrounded command has not finished yet; track until SYSTEM_MESSAGE reports exit code 0 (PR4 HIGH-3).
                                    if cmd_str:
                                        pending_bg_commands[bg_m.group(1)] = {
                                            "planner_step": t_planner_step,
                                            "cmd": cmd_str,
                                        }
                                elif not _gh_command_failed(out_text):
                                    if cmd_str:
                                        verified_commands.append(
                                            {
                                                "planner_step": t_planner_step,
                                                "result_step": step_idx,
                                                "cmd": cmd_str,
                                            }
                                        )
                                    if gh_info:
                                        gh_events.append(
                                            {
                                                "planner_step": t_planner_step,
                                                "result_step": step_idx,
                                                "actions": list(gh_info.get("actions") or []),
                                                "pr_draft": bool(gh_info.get("pr_draft")),
                                                "issue_labels": list(gh_info.get("issue_labels") or []),
                                                "issue_create_calls": [
                                                    list(c) for c in (gh_info.get("issue_create_calls") or [])
                                                ],
                                                "issue_list_calls": [
                                                    list(c) for c in (gh_info.get("issue_list_calls") or [])
                                                ],
                                                "issue_urls": [
                                                    (slug.lower(), int(num))
                                                    for slug, num in GH_ISSUE_URL_RE.findall(out_text)
                                                ],
                                                "pr_urls": [
                                                    (slug.lower(), int(num))
                                                    for slug, num in GH_PR_URL_RE.findall(out_text)
                                                ],
                                            }
                                        )
                        elif t_name == "__mcp__" and t_payload and status == "DONE":
                            mcp_text = content
                            if "content" in (step.get("truncated_fields") or []):
                                full_mcp = _load_full_step_content(transcript_path, step_idx)
                                if full_mcp:
                                    mcp_text = full_mcp
                            if not _mcp_tool_failed(mcp_text):
                                verified_mcp_calls.append(
                                    {
                                        "planner_step": t_planner_step,
                                        "result_step": step_idx,
                                        "server": str(t_payload.get("server") or ""),
                                        "tool": str(t_payload.get("tool") or ""),
                                    }
                                )
                        elif t_name == "invoke_subagent" and t_payload and status == "DONE":
                            m = SUBAGENT_CREATED_RE.search(content)
                            if m:
                                try:
                                    meta = json.loads(m.group(1))
                                    cid = str(meta.get("conversationId") or "")
                                    if cid:
                                        reviewer_spawns[cid] = {
                                            "spawn_step": t_planner_step,
                                            "result_step": step_idx,
                                        }
                                except Exception:
                                    pass

                elif src == "SYSTEM" and typ == "SYSTEM_MESSAGE" and step_idx >= turn_start_step:
                    content = str(step.get("content") or "")
                    hm = SUBAGENT_MSG_HEADER_RE.search(content)
                    if not hm:
                        continue
                    sender = hm.group(1)
                    if sender in pending_bg_commands:
                        if "content" in (step.get("truncated_fields") or []):
                            full_bg = _load_full_step_content(transcript_path, step_idx)
                            if full_bg:
                                content = full_bg
                        bg_info = pending_bg_commands[sender]
                        fm = BG_TASK_FINISHED_RE.search(content)
                        result_body = fm.group(2) if fm else hm.group(2)
                        if _extract_command_exit_code(result_body) == 0:
                            verified_commands.append(
                                {
                                    "planner_step": bg_info["planner_step"],
                                    "result_step": step_idx,
                                    "cmd": bg_info["cmd"],
                                }
                            )
                        continue
                    if sender not in reviewer_spawns:
                        continue
                    if "content" in (step.get("truncated_fields") or []):
                        full_content = _load_full_step_content(transcript_path, step_idx)
                        if full_content:
                            content = full_content
                    parsed = _parse_verdict_from_text(content, settings)
                    if parsed is not None:
                        spawn_info = reviewer_spawns[sender]
                        parsed["reply_step"] = step_idx
                        parsed["spawn_step"] = spawn_info["spawn_step"]
                        parsed["result_step"] = spawn_info["result_step"]
                        parsed["sender"] = sender
                        result["verdicts"].append(parsed)
    except Exception:
        pass

    result["edit_paths"] = edit_paths
    result["all_edit_paths"] = all_edit_paths
    result["edit_events"] = edit_events
    result["worktree_add_events"] = worktree_add_events
    result["gh_events"] = gh_events
    result["verified_commands"] = verified_commands
    result["verified_mcp_calls"] = verified_mcp_calls
    result["reviewer_spawns"] = reviewer_spawns
    return result


def state_file_path(conversation_id: str) -> Path:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    safe_cid = re.sub(r"[^a-zA-Z0-9._-]+", "_", conversation_id or "default")
    return STATE_DIR / f".adversarial_review_state_{safe_cid}.json"


def load_state(path: Path) -> dict[str, Any]:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def save_state(path: Path, state: dict[str, Any]) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.{secrets.token_hex(4)}.tmp")
    try:
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt < 4:
                    time.sleep(0.01 * (attempt + 1))
                else:
                    raise
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass


def _has_skip_token(text: str, settings: dict[str, Any]) -> bool:
    if not text:
        return False
    low = text.lower()
    for tok in settings.get("skip_tokens", []):
        if tok and tok.lower() in low:
            return True
    return False


def _stamp_new_verdicts(
    state: dict[str, Any],
    scan: dict[str, Any],
    changes: dict[str, Any],
) -> None:
    stamped: dict[str, Any] = state.setdefault("stamped_verdicts", {})
    fp = changes["fingerprint"]
    for v in scan["verdicts"]:
        key = str(v["reply_step"])
        if key not in stamped:
            stamped[key] = {
                "reply_step": v["reply_step"],
                "spawn_step": v["spawn_step"],
                "result_step": v["result_step"],
                "sender": v["sender"],
                "fingerprint": fp,
            }


def _try_seal_pass_verdicts(
    state: dict[str, Any],
    scan: dict[str, Any],
    changes: dict[str, Any],
    cwd: str,
    settings: dict[str, Any],
    artifact_dir: str,
    git_timeout: float = 4.0,
) -> bool:
    """Seal the latest valid PASS verdict in state['pass_seal'] and clear pre-PASS tool_edits.

    Returns True if a new PASS verdict was sealed on this call.
    """
    # Never stamp or seal when git verification failed (would stamp a degraded path-keyed fingerprint).
    if not changes.get("git_ok", True) or any(
        k == "__git_verification_failed__" or k.endswith("/__git_verification_failed__")
        for k in (changes.get("code_files") or [])
    ):
        return False

    _stamp_new_verdicts(state, scan, changes)
    if not changes.get("code_files"):
        return False

    turn_start = int(state.get("turn_start_step", 0))
    prev_seal = _get_valid_pass_seal(state, scan)
    prev_reply_step = int(prev_seal["reply_step"]) if prev_seal else -1

    stamped_map: dict[str, Any] = state.get("stamped_verdicts") or {}
    spawn_fps: dict[str, str] = state.get("spawn_fingerprints") or {}
    live_fp = changes["fingerprint"]

    last_edit_step = max(int(state.get("last_code_edit_step", -1)), int(scan.get("last_code_edit_step", -1)))

    candidates: list[dict[str, Any]] = []
    for v in scan.get("verdicts") or []:
        if not v.get("passed"):
            continue
        spawn_step = int(v["spawn_step"])
        reply_step = int(v["reply_step"])
        if spawn_step < turn_start or reply_step <= prev_reply_step:
            continue
        if prev_reply_step >= 0 and spawn_step <= prev_reply_step:
            continue
        if spawn_step <= last_edit_step:
            continue

        st_entry = stamped_map.get(str(reply_step)) or {}
        reply_fp = st_entry.get("fingerprint", live_fp)
        spawn_fp = spawn_fps.get(str(v["result_step"]))
        if spawn_fp is None:
            spawn_fp = spawn_fps.get(str(spawn_step))
        if reply_fp != live_fp:
            continue
        if spawn_fp is not None and spawn_fp != live_fp:
            continue
        candidates.append(v)

    if not candidates:
        return False

    candidates.sort(key=lambda v: int(v["reply_step"]))
    best = candidates[-1]

    known_main_root = str(
        ((prev_seal or {}).get("main_repo") or {}).get("repo_root")
        or (state.get("baseline") or {}).get("repo_root")
        or ""
    )
    main_repo = snapshot_git_baseline(cwd, settings, artifact_dir, timeout=git_timeout)
    if known_main_root and (not main_repo.get("repo_root") or not main_repo.get("git_ok")):
        # Transient git failure on a known git repo: refuse to persist a hollow seal.
        return False

    main_root = main_repo.get("repo_root") or ""
    main_root_cmp = _norm_compare(main_root) if main_root else ""
    main_repo_key = str(main_repo.get("common_dir") or main_root_cmp)

    reviewed_by_repo: dict[str, dict[str, str]] = {}
    for rk, rm in ((prev_seal or {}).get("reviewed_rel_hashes_by_repo") or {}).items():
        if isinstance(rm, dict):
            reviewed_by_repo[rk] = dict(rm)
    if not reviewed_by_repo and main_repo_key and isinstance((prev_seal or {}).get("reviewed_rel_hashes"), dict):
        reviewed_by_repo[main_repo_key] = dict(prev_seal["reviewed_rel_hashes"])

    def _put_reviewed(repo_key: str, rel_path: str, file_hash: str) -> None:
        if not repo_key:
            return
        reviewed_by_repo.setdefault(repo_key, {})[_norm_posix(rel_path)] = file_hash

    # Collect all still-existing worktrees (from previous seal + tracked worktrees + newly touched worktrees)
    # and freshly re-snapshot EVERY one so Round 2+ re-seals never keep stale snapshots.
    wt_roots_to_snap: set[str] = set()
    for wt_k, wt_s in ((prev_seal or {}).get("worktree_seals") or {}).items():
        cand = str((wt_s or {}).get("repo_root") or wt_k)
        if cand and os.path.isdir(cand):
            wt_roots_to_snap.add(_resolve_abs(cand))
    for wt_k, wt_s in (state.get("tracked_worktrees") or {}).items():
        cand = str((wt_s or {}).get("repo_root") or wt_k)
        if cand and os.path.isdir(cand):
            wt_roots_to_snap.add(_resolve_abs(cand))

    non_git_hashes: dict[str, str] = dict((prev_seal or {}).get("non_git_hashes") or {})
    repo_cache: dict[str, str] = {}
    explicit_reviewed: list[tuple[str, str, str]] = []

    for key, file_hash in (changes.get("code_hashes") or {}).items():
        if (
            key == "__git_verification_failed__"
            or key.endswith("/__git_verification_failed__")
            or key.endswith("/__worktree_removed_before_pass__")
        ):
            continue
        if not os.path.isabs(key):
            explicit_reviewed.append((main_repo_key, key, file_hash))
            continue
        file_repo = _git_root_for_file(key, repo_cache, timeout=git_timeout)
        if file_repo and main_root_cmp and _norm_compare(file_repo) == main_root_cmp:
            rel = _norm_posix(os.path.relpath(key, _resolve_abs(main_root)))
            explicit_reviewed.append((main_repo_key, rel, file_hash))
            continue
        if file_repo:
            wt_root_abs = _resolve_abs(file_repo)
            wt_roots_to_snap.add(wt_root_abs)
            wt_common = git_common_dir(wt_root_abs, timeout=git_timeout) or _norm_compare(wt_root_abs)
            rel = _norm_posix(os.path.relpath(key, wt_root_abs))
            explicit_reviewed.append((wt_common, rel, file_hash))
        else:
            non_git_hashes[key] = file_hash

    worktree_seals: dict[str, dict[str, Any]] = {}
    for wt_root_abs in sorted(wt_roots_to_snap):
        if main_root_cmp and _norm_compare(wt_root_abs) == main_root_cmp:
            continue
        wt_snap = snapshot_git_baseline(wt_root_abs, settings, artifact_dir, timeout=git_timeout)
        if not wt_snap.get("repo_root") or not wt_snap.get("git_ok"):
            return False
        wt_branch = _git_current_branch(wt_root_abs, timeout=git_timeout)
        wt_snap["branch"] = wt_branch
        brc = git_ref_reflog_count(wt_root_abs, f"refs/heads/{wt_branch}", timeout=git_timeout) if wt_branch else -1
        wt_snap["branch_reflog_count"] = brc
        bp = _reflog_prefix_digest(wt_root_abs, f"refs/heads/{wt_branch}", brc, timeout=git_timeout) if (wt_branch and brc > 0) else ""
        wt_snap["branch_reflog_prefix_sha"] = "" if bp == "__ERROR__" else bp
        worktree_seals[wt_root_abs] = wt_snap

    # Populate reviewed_by_repo strictly from explicitly reviewed code files (never blindly
    # dumping untouched pre-existing dirty files from main_repo or tracked worktrees; MEDIUM-3).
    for repo_key, rel_path, file_hash in explicit_reviewed:
        _put_reviewed(repo_key, rel_path, file_hash)

    # Aggregate and deduplicate unrelated_issues across all verified verdicts in this review cycle
    # so Round-1 unrelated findings are preserved when Round-2+ PASS returns `unrelated_issues: []` (PR2 MEDIUM-1).
    agg_unrelated: list[dict[str, str]] = []
    seen_unrelated: set[tuple[str, str]] = set()
    earliest_unrelated_reply_step = -1
    best_reply_step = int(best["reply_step"])
    for v in sorted(scan.get("verdicts") or [], key=lambda x: int(x.get("reply_step", -1))):
        v_spawn = int(v.get("spawn_step", -1))
        v_reply = int(v.get("reply_step", -1))
        if v_spawn < turn_start or v_spawn <= prev_reply_step or v_reply > best_reply_step:
            continue
        v_unrel = v.get("unrelated_issues") or []
        if v_unrel and earliest_unrelated_reply_step < 0:
            earliest_unrelated_reply_step = v_reply
        for item in v_unrel:
            if not isinstance(item, dict):
                continue
            dedup_k = (str(item.get("title") or "").strip().lower(), str(item.get("location") or "").strip().lower())
            if dedup_k not in seen_unrelated:
                seen_unrelated.add(dedup_k)
                agg_unrelated.append(dict(item))

    state["pass_seal"] = {
        "reply_step": best_reply_step,
        "spawn_step": int(best["spawn_step"]),
        "result_step": int(best["result_step"]),
        "sender": str(best["sender"]),
        "fingerprint": live_fp,
        "main_repo": main_repo,
        "worktree_seals": worktree_seals,
        "reviewed_rel_hashes_by_repo": reviewed_by_repo,
        "non_git_hashes": non_git_hashes,
        "unrelated_issues": agg_unrelated,
        "unrelated_issues_since_step": earliest_unrelated_reply_step if earliest_unrelated_reply_step >= 0 else best_reply_step,
    }
    # Clear pre-PASS tool_edits and tracked worktrees so deleted worktree paths are not
    # re-hashed forever; only post-PASS edits/worktrees will repopulate them.
    state["tool_edits"] = {}
    state["tracked_worktrees"] = {}
    state["pending_worktree_code"] = {}
    state["pending_sealed_worktree_code"] = {}
    state["superseded_worktree_code"] = {}
    state["cleanly_removed_worktrees"] = {}
    state["worktree_retired_watermarks"] = {}
    state["dynamic_fallback_resolved_steps"] = []
    state["gate_blocks"] = 0
    state["workflow_gate_blocks"] = 0
    state["build_gate_blocks"] = 0
    return True


def _init_turn_state(
    cid: str,
    cwd: str,
    user_step: int,
    settings: dict[str, Any],
    artifact_dir: str,
    git_timeout: float = 4.0,
) -> dict[str, Any]:
    base = snapshot_git_baseline(cwd, settings, artifact_dir, timeout=git_timeout)
    base_root = str(base.get("repo_root") or "")
    if base_root:
        base["pre_existing_worktrees"] = sorted(
            {_norm_compare(wt_p) for wt_p, _br in _list_git_worktree_entries(base_root, timeout=git_timeout) if wt_p}
        )
    else:
        base["pre_existing_worktrees"] = []
    return {
        "conversation_id": cid,
        "last_user_step_index": user_step,
        "turn_start_step": max(0, user_step),
        "baseline": base,
        "tool_edits": {},
        "tracked_worktrees": {},
        "pending_worktree_code": {},
        "pending_sealed_worktree_code": {},
        "superseded_worktree_code": {},
        "cleanly_removed_worktrees": {},
        "worktree_retired_watermarks": {},
        "dynamic_fallback_resolved_steps": [],
        "last_code_edit_step": -1,
        "spawn_fingerprints": {},
        "stamped_verdicts": {},
        "pass_seal": None,
        "gate_blocks": 0,
        "workflow_gate_blocks": 0,
        "build_gate_blocks": 0,
    }


def _evaluate_github_workflow_gate(
    state: dict[str, Any],
    scan: dict[str, Any],
    settings: dict[str, Any],
    cwd: str,
    latest_user_text: str,
    last_user_input: str,
) -> str | None:
    """Return a Stop block reason if strict GitHub workflow requirements (Issue, PR, Ready/Merge,
    unrelated_issues filing) are incomplete after code passed review; otherwise None.
    """
    if _has_gh_skip_token(last_user_input) or _has_gh_skip_token(latest_user_text):
        return None
    wf = settings.get("workflow") if isinstance(settings.get("workflow"), dict) else {}
    req_issue = bool(wf.get("require_github_issue", True))
    req_pr = bool(wf.get("require_github_pr", True))
    file_unrelated = bool(wf.get("file_unrelated_issues", True))
    if not (req_issue or req_pr or file_unrelated):
        return None

    main_root = _infer_active_repo_root(state, scan, cwd, timeout=2.0)
    if not main_root:
        return None

    remote_name = str(wf.get("github_remote") or "origin")
    gh_slug = _get_github_repo_slug(main_root, remote_name=remote_name, timeout=2.0)
    if not gh_slug:
        if bool(wf.get("allow_no_github_fallback", True)):
            return None
        return (
            "[AGY-FORGE WORKFLOW GATE — STOP BLOCKED]\n"
            f"No GitHub remote (`{remote_name}`) detected and `workflow.allow_no_github_fallback` is false.\n"
            "Configure this repository with `.agy-forge.json` (run the `agy-forge-setup` skill) or add a GitHub remote."
        )

    gh_events: list[dict[str, Any]] = list(scan.get("gh_events") or [])
    user_has_issue_ref = bool(
        USER_ISSUE_REF_RE.search(latest_user_text or "") or USER_ISSUE_REF_RE.search(last_user_input or "")
    )
    label = str(wf.get("unrelated_issue_label") or "agy-discovered")
    label_low = label.lower()

    has_issue = False
    has_pr = False
    latest_pr_create_step = -1
    latest_pr_was_draft = False
    latest_pr_finalized_step = -1

    for ev in gh_events:
        actions = set(ev.get("actions") or [])
        p_step = int(ev.get("planner_step", -1))
        issue_slugs = {slug for slug, _num in (ev.get("issue_urls") or [])}
        pr_slugs = {slug for slug, _num in (ev.get("pr_urls") or [])}

        # Exclude `agy-discovered` unrelated-issue filings from satisfying the main feature Issue requirement (PR2 MEDIUM-2).
        if "issue:create" in actions and gh_slug in issue_slugs:
            create_calls = ev.get("issue_create_calls")
            if isinstance(create_calls, list) and create_calls:
                if any(label_low not in {str(lb).lower() for lb in lbs} for lbs in create_calls):
                    has_issue = True
            elif label_low not in {str(lb).lower() for lb in (ev.get("issue_labels") or [])}:
                has_issue = True
        if "issue:view" in actions and (gh_slug in issue_slugs or user_has_issue_ref):
            has_issue = True

        if "pr:create" in actions and gh_slug in pr_slugs:
            has_pr = True
            if p_step >= latest_pr_create_step:
                latest_pr_create_step = p_step
                latest_pr_was_draft = bool(ev.get("pr_draft"))
        if ("pr:view" in actions or "pr:merge" in actions) and gh_slug in pr_slugs:
            has_pr = True
        if "pr:ready" in actions or "pr:merge" in actions:
            latest_pr_finalized_step = max(latest_pr_finalized_step, p_step)

    # Live fallback for resumed PR branches when transcript lacks `gh pr create` / `gh issue create`.
    live_pr: dict[str, Any] | None = None
    if (req_pr and not has_pr) or (req_issue and not has_issue) or (
        latest_pr_was_draft and latest_pr_finalized_step < latest_pr_create_step
    ):
        cand_branches: list[str] = []
        seal = _get_valid_pass_seal(state, scan)
        for wt_s in ((seal or {}).get("worktree_seals") or {}).values():
            br = str((wt_s or {}).get("branch") or "")
            if br and br not in cand_branches:
                cand_branches.append(br)
        for wt_s in (state.get("tracked_worktrees") or {}).values():
            br = str((wt_s or {}).get("branch") or "")
            if br and br not in cand_branches:
                cand_branches.append(br)
        cur_br = _git_current_branch(main_root, timeout=2.0)
        wf_pb = wf.get("protected_branches")
        protected_raw = wf_pb if isinstance(wf_pb, list) else ["main", "master", "dev", "develop"]
        protected_set = {str(b).lower() for b in protected_raw}
        if cur_br and cur_br.lower() not in protected_set and cur_br not in cand_branches:
            cand_branches.append(cur_br)
        for br in cand_branches:
            live_pr = _query_gh_pr_for_branch(main_root, br, gh_slug, timeout=5.0)
            if live_pr:
                has_pr = True
                pr_body = str(live_pr.get("body") or "")
                if USER_ISSUE_REF_RE.search(pr_body):
                    has_issue = True
                break

    missing: list[str] = []
    if req_issue and not has_issue:
        missing.append(
            f"- Missing GitHub Issue on `{gh_slug}`: create one with `gh issue create` (or inspect the referenced issue with `gh issue view <N>`)."
        )
    if req_pr and not has_pr:
        missing.append(
            f"- Missing GitHub PR on `{gh_slug}`: push your worktree branch and open a PR (`gh pr create --draft --body \"Closes #<N>\"`)."
        )
    if (
        req_pr
        and has_pr
        and bool(wf.get("pr_draft_during_review", True))
        and bool(wf.get("pr_auto_merge", True))
    ):
        live_is_open_draft = bool(
            live_pr is not None
            and bool(live_pr.get("isDraft"))
            and str(live_pr.get("state") or "").upper() != "MERGED"
        )
        transcript_still_draft = (
            latest_pr_was_draft
            and latest_pr_finalized_step < latest_pr_create_step
            and (live_pr is None or live_is_open_draft)
        )
        resumed_still_draft = live_is_open_draft and latest_pr_finalized_step < 0
        if transcript_still_draft or resumed_still_draft:
            strategy = str(wf.get("pr_merge_strategy") or "rebase")
            missing.append(
                f"- PR is still Draft after PASS: mark Ready (`gh pr ready`), merge (`gh pr merge --{strategy} --delete-branch`), fast-forward main, and remove the worktree."
            )

    if file_unrelated:
        seal = _get_valid_pass_seal(state, scan)
        unrelated = list((seal or {}).get("unrelated_issues") or [])
        since_step = (
            int(seal.get("unrelated_issues_since_step", seal.get("reply_step", -1)))
            if isinstance(seal, dict)
            else -1
        )
        if unrelated and since_step >= 0:
            handled_unrelated = False
            for ev in gh_events:
                if max(int(ev.get("planner_step", -1)), int(ev.get("result_step", -1))) <= since_step:
                    continue
                actions = set(ev.get("actions") or [])
                issue_slugs = {s for s, _ in (ev.get("issue_urls") or [])}
                create_calls = ev.get("issue_create_calls")
                list_calls = ev.get("issue_list_calls")
                has_unrel_create = (
                    "issue:create" in actions
                    and gh_slug in issue_slugs
                    and (
                        any(label_low in {str(lb).lower() for lb in lbs} for lbs in create_calls)
                        if isinstance(create_calls, list) and create_calls
                        else label_low in {str(lb).lower() for lb in (ev.get("issue_labels") or [])}
                    )
                )
                has_unrel_list = "issue:list" in actions and (
                    any(label_low in {str(lb).lower() for lb in lbs} for lbs in list_calls)
                    if isinstance(list_calls, list) and list_calls
                    else label_low in {str(lb).lower() for lb in (ev.get("issue_labels") or [])}
                )
                if has_unrel_create or has_unrel_list:
                    handled_unrelated = True
                    break
            if not handled_unrelated:
                titles = ", ".join(u.get("title", "")[:60] for u in unrelated[:5])
                missing.append(
                    f"- Unfiled `unrelated_issues` ({len(unrelated)}) from reviewer ({titles}): "
                    f"silently deduplicate via `gh issue list --state open --label {label}` and file new issues via `gh issue create --label {label}`."
                )

    if not missing:
        return None
    return (
        f"[AGY-FORGE WORKFLOW GATE — STOP BLOCKED ({gh_slug})]\n"
        "Code review passed, but required Forge workflow steps are incomplete:\n"
        + "\n".join(missing)
        + "\n\nComplete the item(s) above (or configure per-repo overrides in `.agy-forge.json` via `agy-forge-setup`, or opt out with `#nogh`)."
    )


def _settings_for_repo_target(
    target_path: str,
    base_settings: dict[str, Any],
    default_settings: dict[str, Any],
    repo_hint: str,
    cache: dict[str, dict[str, Any]],
    *,
    fallback_repo: str = "",
    timeout: float = 2.0,
) -> dict[str, Any]:
    """Resolve per-repo effective settings for a worktree/repo target, cached by main repo root."""
    main_root = _resolve_main_repo_root(target_path, timeout=timeout) if target_path else ""
    if not main_root and fallback_repo:
        main_root = _resolve_main_repo_root(fallback_repo, timeout=timeout)
    if not main_root or _norm_compare(main_root) == _norm_compare(repo_hint):
        return default_settings
    key = _norm_compare(main_root)
    if key not in cache:
        cache[key] = load_effective_settings(base_settings, main_root, timeout=timeout)
    return cache[key]


def _scan_and_reload_repo_settings(
    transcript_path: str,
    turn_start: int,
    base_settings: dict[str, Any],
    settings: dict[str, Any],
    state: dict[str, Any],
    repo_hint: str,
    cwd: str,
    artifact_dir: str,
    *,
    last_user_input: str = "",
    latest_user_text: str = "",
    check_skip_tokens: bool = False,
    timeout: float = 2.0,
) -> tuple[dict[str, Any], dict[str, Any], str, bool]:
    """Scan transcript, re-resolve per-repo settings for non-git cwd, and re-scan if settings changed.

    Returns (scan, effective_settings, inferred_repo, should_skip).
    """
    scan = scan_transcript_reviews(transcript_path, turn_start, settings, artifact_dir, cwd=cwd)
    inferred_repo = _infer_active_repo_root(state, scan, cwd, timeout=timeout)
    if inferred_repo and _norm_compare(inferred_repo) != _norm_compare(repo_hint):
        reloaded = load_effective_settings(base_settings, inferred_repo, timeout=timeout)
        if not reloaded.get("enabled", True):
            return scan, reloaded, inferred_repo, True
        if check_skip_tokens and (
            _has_skip_token(last_user_input, reloaded) or _has_skip_token(latest_user_text, reloaded)
        ):
            return scan, reloaded, inferred_repo, True
        changed = reloaded != settings
        settings = reloaded
        if changed:
            scan = scan_transcript_reviews(transcript_path, turn_start, settings, artifact_dir, cwd=cwd)
    return scan, settings, inferred_repo, False


def handle_event(ev: dict[str, Any], settings: dict[str, Any] | None = None) -> dict[str, Any]:
    event = str(ev.get("hookEventName") or "")
    base_settings = load_settings() if settings is None else _merge_typed_settings(DEFAULT_SETTINGS, settings)
    if not base_settings.get("enabled", True):
        return {"decision": "allow"} if event == "PreToolUse" else {}

    cid = str(ev.get("conversationId") or os.environ.get("ANTIGRAVITY_CONVERSATION_ID") or "")
    cwd = str(ev.get("cwd") or "")
    transcript_path = str(ev.get("transcriptPath") or "")
    artifact_dir = str(ev.get("artifactDirectoryPath") or "")
    last_user_input = str(ev.get("lastUserInput") or "")

    is_subagent, is_reviewer = detect_agent_identity(transcript_path)

    # PreToolUse:
    # 1. Enforce strict read-only boundary inside the adversarial reviewer subagent.
    # 2. Prevent any agent from tampering with gate state files or unauthorized `.agy-forge.json`.
    # 3. Enforce `workflow.require_worktree` by blocking non-doc code edits on protected branches
    #    in the main checkout (directing the agent to work inside an isolated git worktree).
    # IMPORTANT: Antigravity PreToolUse hooks MUST emit explicit {"decision": "allow"}
    # when permitting a tool call; returning {} is treated as a denial.
    if event == "PreToolUse":
        tool_call = ev.get("toolCall") or {}
        tool_name = str(tool_call.get("name") or "")
        args = tool_call.get("args") or {}
        if tool_name in ("write_file", "edit_file"):
            if is_reviewer and base_settings.get("block_reviewer_writes", True):
                return {
                    "decision": "deny",
                    "reason": (
                        "Adversarial reviewer subagent is strictly read-only and may not "
                        "modify files. Report findings in your verdict instead."
                    ),
                }
            target_path = _unquote_arg(args.get("Path") or args.get("path") or "")
            if target_path and _is_gate_state_path(target_path, cwd):
                return {
                    "decision": "deny",
                    "reason": "Modifying adversarial-review gate state files is not permitted.",
                }
            if target_path and _is_repo_config_path(target_path, cwd):
                if is_subagent:
                    return {
                        "decision": "deny",
                        "reason": "Subagents are not permitted to modify `.agy-forge.json`.",
                    }
                _, latest_user_text = find_latest_user_turn(transcript_path)
                if _user_authorized_config_edit(last_user_input, latest_user_text):
                    return {"decision": "allow"}
                return {
                    "decision": "deny",
                    "reason": (
                        "Modifying `.agy-forge.json` is only permitted when the user explicitly "
                        "requests agy-forge setup or configuration (e.g. `agy-forge-setup`)."
                    ),
                }
            if target_path and not is_subagent:
                abs_p = _resolve_abs(target_path, cwd)
                file_repo = _git_root_for_file(abs_p, {}, timeout=2.0) if abs_p else ""
                eff_settings = load_effective_settings(base_settings, file_repo or cwd, timeout=2.0)
                if not eff_settings.get("enabled", True):
                    return {"decision": "allow"}
                _, latest_user_text = find_latest_user_turn(transcript_path)
                file_policy = _resolve_effective_policy_for_files(
                    eff_settings,
                    [abs_p] if abs_p else [],
                    repo_root=file_repo or cwd,
                    user_text=f"{last_user_input}\n{latest_user_text}",
                )
                wf = file_policy["workflow"]
                if (
                    bool(wf.get("require_worktree", True))
                    and file_repo
                    and not _is_linked_worktree(file_repo)
                    and not is_ignored_path(abs_p, eff_settings, artifact_dir, base_dir=file_repo or cwd)
                    and not is_doc_file(abs_p, eff_settings)
                    and not _has_skip_token(last_user_input, eff_settings)
                    and not _has_skip_token(latest_user_text, eff_settings)
                    and not _has_worktree_skip_token(last_user_input)
                    and not _has_worktree_skip_token(latest_user_text)
                ):
                    rc_h, _ = _run_git(file_repo, ["rev-parse", "--verify", "HEAD"], timeout=2.0)
                    if rc_h == 0:
                        cur_br = _git_current_branch(file_repo, timeout=2.0)
                        wf_pb = wf.get("protected_branches")
                        protected_raw = wf_pb if isinstance(wf_pb, list) else ["main", "master", "dev", "develop"]
                        protected_set = {str(b).lower() for b in protected_raw}
                        base_br = str(wf.get("base_branch") or "auto").strip().lower()
                        if base_br and base_br != "auto":
                            protected_set.add(base_br)
                        if (not cur_br) or (cur_br.lower() in protected_set):
                            br_label = cur_br or "detached HEAD"
                            wt_root_hint = str(wf.get("worktree_root") or "../").rstrip("/\\")
                            repo_name = os.path.basename(file_repo.rstrip("/\\")) or "repo"
                            return {
                                "decision": "deny",
                                "reason": (
                                    f"[AGY-FORGE WORKTREE GUARD] Direct code edits on protected branch `{br_label}` "
                                    "in the main checkout are blocked (`workflow.require_worktree: true`).\n"
                                    "Required steps:\n"
                                    "1. If not done yet, create/identify the GitHub Issue (`gh issue create` or `gh issue view <N>`).\n"
                                    f"2. Create an isolated worktree: `git worktree add -b feat/issue-<N>-<slug> {wt_root_hint}/{repo_name}_issue-<N> {cur_br or 'HEAD'}`.\n"
                                    "3. Perform all code edits inside that worktree directory.\n"
                                    "(To customize per-repo rules, run `agy-forge-setup` to edit `.agy-forge.json`, or opt out with `#noworktree`.)"
                                ),
                            }
        elif tool_name == "run_command":
            cmd_line = _unquote_arg(args.get("CommandLine") or args.get("commandLine") or "")
            if cmd_line:
                pre_repo = _resolve_main_repo_root(cwd, timeout=2.0) if cwd else ""
                if not pre_repo and cid:
                    pre_state = load_state(state_file_path(cid))
                    pre_repo = _infer_active_repo_root(pre_state, None, cwd, timeout=2.0)
                if not pre_repo:
                    pre_repo = _infer_repo_from_command(cmd_line, cwd, timeout=2.0)
                eff_settings = load_effective_settings(base_settings, pre_repo or cwd, timeout=2.0)
                if not eff_settings.get("enabled", True) or not _has_blocking_build_policies(eff_settings):
                    return {"decision": "allow"}
                _, latest_user_text = find_latest_user_turn(transcript_path)
                return _evaluate_pretool_run_command(
                    cmd_line, eff_settings, last_user_input, latest_user_text
                )
        elif tool_name in ("invoke_subagent", "swarm"):
            pre_repo = _resolve_main_repo_root(cwd, timeout=2.0) if cwd else ""
            if not pre_repo and cid:
                pre_state = load_state(state_file_path(cid))
                pre_repo = _infer_active_repo_root(pre_state, None, cwd, timeout=2.0)
            eff_settings = load_effective_settings(base_settings, pre_repo or cwd, timeout=2.0)
            return _evaluate_pretool_model_tier(tool_name, args, eff_settings)
        return {"decision": "allow"}

    # Subagents never enter the top-level review gate (prevents recursion).
    if is_subagent:
        return {}

    st_path = state_file_path(cid)
    state = load_state(st_path)
    repo_hint = _infer_active_repo_root(state, None, cwd, timeout=2.0) or cwd
    settings = load_effective_settings(base_settings, repo_hint, timeout=2.0)
    if not settings.get("enabled", True):
        return {}

    if event == "PreInvocation":
        latest_user_step, _latest_user_text = find_latest_user_turn(transcript_path)
        prev_user_step = int(state.get("last_user_step_index", -1))

        # Starting subagent before step 1 ([Message]) is flushed to transcript.jsonl has
        # neither a USER_INPUT step nor lastUserInput. Skip baseline/state creation cleanly.
        if "baseline" not in state and latest_user_step < 0 and not last_user_input.strip():
            return {}

        # ONLY initialize/reset turn state on first invocation OR when a genuinely new
        # USER_EXPLICIT turn starts — NEVER on subagent/task wakeups or Stop continuations
        # (Antigravity emits invocationNum == 0 on those wakeups!).
        if "baseline" not in state:
            state = _init_turn_state(cid, cwd, latest_user_step, settings, artifact_dir, git_timeout=4.0)
            save_state(st_path, state)
            return {}
        if prev_user_step < 0 and latest_user_step == 0:
            # First turn's USER_INPUT (step 0) flushed after initial PreInvocation;
            # latch without wiping baseline/edits (even when wakeup has invocationNum == 0).
            state["last_user_step_index"] = 0
        elif latest_user_step >= 0 and latest_user_step > prev_user_step:
            state = _init_turn_state(cid, cwd, latest_user_step, settings, artifact_dir, git_timeout=4.0)
            save_state(st_path, state)
            return {}

        # Mid-turn / wakeup invocation: stamp any newly arrived verified reviewer verdicts
        # with the live code fingerprint (and seal valid PASS verdicts while worktrees exist).
        turn_start = int(state.get("turn_start_step", 0))
        scan, settings, _inferred_repo, skip_turn = _scan_and_reload_repo_settings(
            transcript_path,
            turn_start,
            base_settings,
            settings,
            state,
            repo_hint,
            cwd,
            artifact_dir,
            timeout=2.0,
        )
        if skip_turn:
            return {}
        if scan["last_code_edit_step"] > int(state.get("last_code_edit_step", -1)):
            state["last_code_edit_step"] = scan["last_code_edit_step"]
        if scan["verdicts"]:
            changes = compute_active_code_changes(
                cwd, state, scan, settings, artifact_dir, git_timeout=4.0
            )
            _try_seal_pass_verdicts(state, scan, changes, cwd, settings, artifact_dir, git_timeout=4.0)
        save_state(st_path, state)
        return {}

    if event == "PostToolUse":
        tool_call = ev.get("toolCall") or {}
        tool_name = str(tool_call.get("name") or "")
        args = tool_call.get("args") or {}
        step_idx = int(ev.get("stepIdx", -1))

        # Ignore failed non-shell tool calls (e.g. edit_file target not found, denied call).
        # Never ignore errored run_command calls because shell commands mutate disk/git before exiting non-zero.
        if ev.get("error") and tool_name != "run_command":
            return {}

        if "baseline" not in state:
            latest_user_step, _ = find_latest_user_turn(transcript_path)
            state = _init_turn_state(cid, cwd, latest_user_step, settings, artifact_dir, git_timeout=4.0)

        if tool_name in ("write_file", "edit_file"):
            p = _unquote_arg(args.get("Path") or args.get("path") or "")
            if p:
                abs_p = _resolve_abs(p, cwd)
                if not abs_p or _is_gate_state_path(abs_p, cwd) or (
                    bool(artifact_dir) and _path_is_inside_dir(abs_p, _resolve_abs(artifact_dir))
                ):
                    return {}
                file_repo = _git_root_for_file(abs_p, {}, timeout=4.0)
                file_settings = settings
                if file_repo:
                    file_main = _resolve_main_repo_root(file_repo, timeout=2.0) or file_repo
                    if _norm_compare(file_main) != _norm_compare(repo_hint):
                        file_settings = load_effective_settings(base_settings, file_main, timeout=2.0)
                        if not file_settings.get("enabled", True):
                            return {}
                if not is_ignored_path(abs_p, file_settings, artifact_dir, base_dir=file_repo or cwd) and not is_doc_file(abs_p, file_settings):
                    state["last_code_edit_step"] = max(int(state.get("last_code_edit_step", -1)), step_idx)
                    edits = state.setdefault("tool_edits", {})
                    edits[abs_p] = file_sha256(Path(abs_p))
                    if file_repo:
                        active_seal = state.get("pass_seal") if isinstance(state.get("pass_seal"), dict) else None
                        _register_tracked_worktree(
                            state,
                            file_repo,
                            file_settings,
                            artifact_dir,
                            from_add=False,
                            exclude_abs_file=abs_p,
                            active_seal=active_seal,
                            event_step=step_idx,
                            timeout=4.0,
                        )
                        wt_root_abs = _resolve_abs(file_repo)
                        if wt_root_abs in (state.get("tracked_worktrees") or {}):
                            state.setdefault("pending_worktree_code", {}).setdefault(_norm_compare(wt_root_abs), {})[
                                _norm_posix(abs_p)
                            ] = edits[abs_p]
                    save_state(st_path, state)
        elif tool_name == "run_command":
            cmd_line = _unquote_arg(args.get("CommandLine") or args.get("commandLine") or "")
            active_seal = state.get("pass_seal") if isinstance(state.get("pass_seal"), dict) else None
            has_wt_kw = "worktree" in cmd_line.lower()
            has_tracked = bool(state.get("tracked_worktrees"))
            has_sealed_wt = bool((active_seal or {}).get("worktree_seals"))
            if not has_wt_kw and not has_tracked and not has_sealed_wt:
                return {}
            is_ro, _ = _classify_run_command(cmd_line)
            registered_any = False
            wt_settings_cache: dict[str, dict[str, Any]] = {}
            cmd_repo = ""
            if not _resolve_main_repo_root(repo_hint, timeout=2.0):
                cmd_repo = _infer_repo_from_command(cmd_line, cwd, timeout=2.0)

            def _wt_settings(target_path: str) -> dict[str, Any]:
                return _settings_for_repo_target(
                    target_path,
                    base_settings,
                    settings,
                    repo_hint,
                    wt_settings_cache,
                    fallback_repo=cmd_repo,
                    timeout=2.0,
                )

            if has_wt_kw:
                pre_existing_wt_cmps = {_norm_compare(k) for k in (state.get("tracked_worktrees") or {}).keys()}
                pre_existing_wt_cmps |= {
                    _norm_compare(str((v or {}).get("repo_root") or k))
                    for k, v in ((active_seal or {}).get("worktree_seals") or {}).items()
                }
                pre_existing_wt_cmps |= {
                    str(p) for p in ((state.get("baseline") or {}).get("pre_existing_worktrees") or []) if p
                }
                registered_cmps: set[str] = set()
                disabled_cmps: set[str] = set()
                parsed_specs = _parse_worktree_add_specs(cmd_line, cwd)
                static_specs = [s for s in parsed_specs if not s.get("is_dynamic")]
                dynamic_specs = [s for s in parsed_specs if s.get("is_dynamic")]
                for spec in static_specs:
                    spec_settings = _wt_settings(spec["path"])
                    if not spec_settings.get("enabled", True):
                        disabled_cmps.add(_norm_compare(_resolve_abs(spec["path"])))
                        continue
                    reg_ok = _register_tracked_worktree(
                        state,
                        spec["path"],
                        spec_settings,
                        artifact_dir,
                        from_add=True,
                        branch_hint=spec.get("branch", ""),
                        has_trailing_cmd=bool(spec.get("has_trailing_cmd")),
                        active_seal=active_seal,
                        event_step=step_idx,
                        live_add=True,
                        timeout=4.0,
                    )
                    if reg_ok:
                        registered_any = True
                        registered_cmps.add(_norm_compare(_resolve_abs(spec["path"])))

                # Defense-in-depth fallback (R12/R13/R14): run whenever `worktree ... add` has any
                # unresolved/dynamic spec OR when `cmd_line` contains unparsed `worktree ... add`
                # invocations (even alongside a decoy static `git worktree add`; R14 HIGH-1).
                fallback_specs = dynamic_specs + [
                    s
                    for s in static_specs
                    if _norm_compare(_resolve_abs(s["path"])) not in registered_cmps
                    and _norm_compare(_resolve_abs(s["path"])) not in disabled_cmps
                ]
                has_removal_in_cmd = bool(_WORKTREE_REMOVAL_KW_RE.search(cmd_line))
                raw_wt_add_count = len(
                    re.findall(r"\bworktree\b.{0,40}?\badd\b", cmd_line, re.IGNORECASE | re.DOTALL)
                )
                unparsed_wt_add_count = max(0, raw_wt_add_count - len(parsed_specs))
                matched_dynamic_count = 0
                matched_dynamic_exact_branch_count = 0
                main_root_fb = str((state.get("baseline") or {}).get("repo_root") or "") or cmd_repo
                main_cmp_fb = _norm_compare(main_root_fb) if main_root_fb else ""
                if fallback_specs and raw_wt_add_count > 0:
                    for wt_p, wt_br in _list_git_worktree_entries(main_root_fb, timeout=4.0):
                        wt_cmp_fb = _norm_compare(wt_p)
                        if not wt_cmp_fb or wt_cmp_fb == main_cmp_fb:
                            continue
                        if wt_cmp_fb in registered_cmps or wt_cmp_fb in pre_existing_wt_cmps:
                            continue
                        if _fallback_matches_worktree_spec(fallback_specs, wt_p, wt_br):
                            fb_settings = _wt_settings(wt_p)
                            if not fb_settings.get("enabled", True):
                                continue
                            if _register_tracked_worktree(
                                state,
                                wt_p,
                                fb_settings,
                                artifact_dir,
                                from_add=True,
                                branch_hint=wt_br,
                                has_trailing_cmd=False,
                                active_seal=active_seal,
                                event_step=step_idx,
                                live_add=True,
                                timeout=4.0,
                            ):
                                registered_any = True
                                registered_cmps.add(wt_cmp_fb)
                                if dynamic_specs and _fallback_matches_worktree_spec(dynamic_specs, wt_p, wt_br):
                                    matched_dynamic_count += 1
                                    if wt_br and any(
                                        s.get("branch")
                                        and not _is_dynamic_token(str(s.get("branch") or ""))
                                        and str(s.get("branch") or "").lower() == wt_br.lower()
                                        for s in dynamic_specs
                                    ):
                                        matched_dynamic_exact_branch_count += 1
                if (
                    unparsed_wt_add_count > 0
                    and not is_ro
                    and re.search(r"\bgit\b.*\bworktree\b.*\badd\b", cmd_line, re.IGNORECASE | re.DOTALL)
                ):
                    # Exotic wrapper fallback (e.g. `python -c "subprocess.run(['git','worktree','add',...])"`),
                    # running even if a decoy static `git worktree add` parsed cleanly (R14 HIGH-1).
                    cmd_low = cmd_line.lower()
                    new_entries = [
                        (wt_p, wt_br)
                        for wt_p, wt_br in _list_git_worktree_entries(main_root_fb, timeout=4.0)
                        if _norm_compare(wt_p)
                        and _norm_compare(wt_p) != main_cmp_fb
                        and _norm_compare(wt_p) not in registered_cmps
                        and _norm_compare(wt_p) not in pre_existing_wt_cmps
                    ]
                    named_entries = [
                        (wt_p, wt_br)
                        for wt_p, wt_br in new_entries
                        if (os.path.basename(wt_p).lower() and os.path.basename(wt_p).lower() in cmd_low)
                        or (wt_br and wt_br.lower() in cmd_low)
                    ]
                    # When removal/prune keywords are present, never let an unnamed concurrent peer
                    # worktree get adopted or mask a created-and-removed exotic worktree (R14 HIGH-1 PoC-1F).
                    entries_to_register = named_entries if has_removal_in_cmd else (named_entries or new_entries)
                    exotic_matched_count = 0
                    for wt_p, wt_br in entries_to_register:
                        ex_settings = _wt_settings(wt_p)
                        if not ex_settings.get("enabled", True):
                            continue
                        if _register_tracked_worktree(
                            state,
                            wt_p,
                            ex_settings,
                            artifact_dir,
                            from_add=True,
                            branch_hint=wt_br,
                            has_trailing_cmd=False,
                            active_seal=active_seal,
                            event_step=step_idx,
                            live_add=True,
                            timeout=4.0,
                        ):
                            registered_any = True
                            exotic_matched_count += 1
                            registered_cmps.add(_norm_compare(wt_p))
                    if has_removal_in_cmd and exotic_matched_count < unparsed_wt_add_count and main_root_fb:
                        unparsed_path = os.path.join(main_root_fb, "__unparsed_worktree_add__")
                        unp_settings = _wt_settings(main_root_fb)
                        if unp_settings.get("enabled", True) and _register_tracked_worktree(
                            state,
                            unparsed_path,
                            unp_settings,
                            artifact_dir,
                            from_add=True,
                            branch_hint="",
                            has_trailing_cmd=True,
                            active_seal=active_seal,
                            event_step=step_idx,
                            live_add=True,
                            timeout=4.0,
                        ):
                            registered_any = True
                # If every dynamic spec matched a real worktree on disk AND no trailing removal could have
                # masked a deleted dynamic worktree via a concurrent peer in the same parent dir (R13 MEDIUM-3),
                # mark this step resolved; otherwise fail closed!
                if dynamic_specs:
                    has_dyn_trailing_removal = has_removal_in_cmd and any(
                        s.get("has_trailing_seg") for s in dynamic_specs
                    )
                    dyn_fully_resolved = (
                        matched_dynamic_count >= len(dynamic_specs)
                        and (not has_dyn_trailing_removal or matched_dynamic_exact_branch_count >= len(dynamic_specs))
                    )
                    if dyn_fully_resolved:
                        dyn_steps = state.setdefault("dynamic_fallback_resolved_steps", [])
                        if step_idx >= 0 and step_idx not in dyn_steps:
                            dyn_steps.append(step_idx)
                    else:
                        for spec in dynamic_specs:
                            dyn_settings = _wt_settings(spec["path"])
                            if not dyn_settings.get("enabled", True):
                                continue
                            if _register_tracked_worktree(
                                state,
                                spec["path"],
                                dyn_settings,
                                artifact_dir,
                                from_add=True,
                                branch_hint=spec.get("branch", ""),
                                has_trailing_cmd=True,
                                active_seal=active_seal,
                                event_step=step_idx,
                                live_add=True,
                                timeout=4.0,
                            ):
                                registered_any = True
            dirty_state = registered_any
            refresh_repo = _infer_active_repo_root(state, None, cwd, timeout=2.0) or cmd_repo
            refresh_settings = _wt_settings(refresh_repo)
            if refresh_settings.get("enabled", True):
                if state.get("tracked_worktrees") and (not is_ro or registered_any):
                    _refresh_pending_worktree_code(
                        state, refresh_settings, artifact_dir, active_seal=active_seal, cmd_line=cmd_line, step_idx=step_idx, timeout=4.0
                    )
                    dirty_state = True
                if has_sealed_wt and (not is_ro or has_wt_kw):
                    _refresh_pending_sealed_worktree_code(
                        state, active_seal, refresh_settings, artifact_dir, cmd_line=cmd_line, step_idx=step_idx, timeout=4.0
                    )
                    dirty_state = True
            if dirty_state:
                save_state(st_path, state)
        elif tool_name == "invoke_subagent":
            prompt_arg = _unquote_arg(args.get("Prompt") or args.get("prompt") or "")
            if REVIEWER_SENTINEL in prompt_arg or _is_reviewer_invocation(args, settings):
                turn_start = int(state.get("turn_start_step", 0))
                scan, settings, _inferred_repo, skip_turn = _scan_and_reload_repo_settings(
                    transcript_path,
                    turn_start,
                    base_settings,
                    settings,
                    state,
                    repo_hint,
                    cwd,
                    artifact_dir,
                    timeout=2.0,
                )
                if skip_turn or not _is_reviewer_invocation(args, settings):
                    return {}
                changes = compute_active_code_changes(
                    cwd, state, scan, settings, artifact_dir, git_timeout=4.0
                )
                spawn_fps = state.setdefault("spawn_fingerprints", {})
                spawn_fps[str(step_idx)] = changes["fingerprint"]
                save_state(st_path, state)
        return {}

    if event == "Stop":
        reason = str(ev.get("terminationReason") or "")
        if reason != "NO_TOOL_CALL":
            return {}
        if not ev.get("fullyIdle", True):
            # Parent is pausing to wait for background subagents/tasks (including the reviewer!).
            return {}

        latest_user_step, latest_user_text = find_latest_user_turn(transcript_path)
        if _has_skip_token(last_user_input, settings) or _has_skip_token(latest_user_text, settings):
            return {}

        if "baseline" not in state:
            state = _init_turn_state(cid, cwd, latest_user_step, settings, artifact_dir, git_timeout=8.0)

        turn_start = int(state.get("turn_start_step", 0))
        # Re-resolve per-repo `.agy-forge.json` from edited files/worktrees when cwd is a non-git parent dir (PR2 MEDIUM-3 / #7).
        scan, settings, inferred_repo, skip_turn = _scan_and_reload_repo_settings(
            transcript_path,
            turn_start,
            base_settings,
            settings,
            state,
            repo_hint,
            cwd,
            artifact_dir,
            last_user_input=last_user_input,
            latest_user_text=latest_user_text,
            check_skip_tokens=True,
            timeout=2.0,
        )
        if skip_turn:
            return {}
        changes = compute_active_code_changes(
            cwd, state, scan, settings, artifact_dir, git_timeout=8.0
        )
        code_files = changes["code_files"]
        fingerprint = changes["fingerprint"]
        active_repo_for_scope = inferred_repo or cwd
        known_wt_roots = _collect_known_worktree_roots(state, active_repo_for_scope)
        combined_user_text = f"{last_user_input}\n{latest_user_text}"

        if not code_files:
            # Pure Q&A, docs-only edits, reverted no-op, or sealed PASS with zero unreviewed post-PASS edits.
            seal = _get_valid_pass_seal(state, scan)
            if seal is not None:
                seal_files = _sealed_reviewed_files(seal)
                seal_policy = _resolve_effective_policy_for_files(
                    settings,
                    seal_files,
                    repo_root=active_repo_for_scope,
                    user_text=combined_user_text,
                    worktree_roots=known_wt_roots,
                )
                last_edit_step_s = max(int(state.get("last_code_edit_step", -1)), scan["last_code_edit_step"])
                max_rounds_s = max(1, int(settings.get("max_rounds", 4)))
                build_reason_s = _evaluate_build_check_gate(
                    state,
                    scan,
                    seal_policy,
                    settings,
                    last_edit_step_s,
                    last_user_input,
                    latest_user_text,
                    sealed_check=True,
                )
                if build_reason_s:
                    b_blocks = int(state.get("build_gate_blocks", 0))
                    if b_blocks < max_rounds_s:
                        state["build_gate_blocks"] = b_blocks + 1
                        save_state(st_path, state)
                        return {"decision": "continue", "reason": build_reason_s}
                wf_reason = _evaluate_github_workflow_gate(
                    state, scan, seal_policy["settings"], cwd, latest_user_text, last_user_input
                )
                if wf_reason:
                    wf_blocks = int(state.get("workflow_gate_blocks", 0))
                    if wf_blocks < 2:
                        state["workflow_gate_blocks"] = wf_blocks + 1
                        save_state(st_path, state)
                        return {"decision": "continue", "reason": wf_reason}
            return {}

        last_edit_step = max(int(state.get("last_code_edit_step", -1)), scan["last_code_edit_step"])
        state["last_code_edit_step"] = last_edit_step

        policy = _resolve_effective_policy_for_files(
            settings,
            code_files,
            repo_root=active_repo_for_scope,
            user_text=combined_user_text,
            worktree_roots=known_wt_roots,
        )
        max_rounds = max(1, int(settings.get("max_rounds", 4)))

        # Build-check gate runs BEFORE adversarial review so compile errors are caught immediately.
        build_reason = _evaluate_build_check_gate(
            state, scan, policy, settings, last_edit_step, last_user_input, latest_user_text
        )
        if build_reason:
            b_blocks = int(state.get("build_gate_blocks", 0))
            if b_blocks < max_rounds:
                state["build_gate_blocks"] = b_blocks + 1
                save_state(st_path, state)
                return {"decision": "continue", "reason": build_reason}

        # When effective policy relaxes adversarial review (`free` or unmandated `user_mandated`),
        # skip the adversarial review gate while still honoring any explicitly mandated GH checks.
        if not policy["require_review"]:
            wf_reason = _evaluate_github_workflow_gate(
                state, scan, policy["settings"], cwd, latest_user_text, last_user_input
            )
            if wf_reason:
                wf_blocks = int(state.get("workflow_gate_blocks", 0))
                if wf_blocks < 2:
                    state["workflow_gate_blocks"] = wf_blocks + 1
                    save_state(st_path, state)
                    return {"decision": "continue", "reason": wf_reason}
            save_state(st_path, state)
            return {}

        if _try_seal_pass_verdicts(state, scan, changes, cwd, settings, artifact_dir, git_timeout=8.0):
            wf_reason = _evaluate_github_workflow_gate(
                state, scan, policy["settings"], cwd, latest_user_text, last_user_input
            )
            if wf_reason:
                wf_blocks = int(state.get("workflow_gate_blocks", 0))
                if wf_blocks < 2:
                    state["workflow_gate_blocks"] = wf_blocks + 1
                    save_state(st_path, state)
                    return {"decision": "continue", "reason": wf_reason}
            save_state(st_path, state)
            return {}

        # Build verified verdicts strictly from live transcript scan (never trusting
        # unverified state-file entries) combined with stamped & spawn fingerprints.
        stamped_map: dict[str, Any] = state.get("stamped_verdicts") or {}
        spawn_fps: dict[str, str] = state.get("spawn_fingerprints") or {}

        verified_turn_verdicts: list[dict[str, Any]] = []
        for v in scan["verdicts"]:
            if int(v["spawn_step"]) < turn_start:
                continue
            key = str(v["reply_step"])
            st_entry = stamped_map.get(key) or {}
            reply_fp = st_entry.get("fingerprint", fingerprint)
            spawn_fp = spawn_fps.get(str(v["result_step"]))
            if spawn_fp is None:
                spawn_fp = spawn_fps.get(str(v["spawn_step"]))
            merged_v = dict(v)
            merged_v["reply_fingerprint"] = reply_fp
            merged_v["spawn_fingerprint"] = spawn_fp
            verified_turn_verdicts.append(merged_v)

        # A verdict matches current code ONLY if:
        # 1. Reviewer was spawned in this turn AFTER the last code edit step (and after any prior PASS seal)
        # 2. Live fingerprint equals reply-time stamped fingerprint (no post-reply run_command edits)
        # 3. If spawn-time fingerprint was captured, it also equals live fingerprint (no spawn-to-reply run_command edits)
        active_seal = _get_valid_pass_seal(state, scan)
        min_spawn_step = int(active_seal["reply_step"]) if active_seal else -1
        matching_verdicts = [
            v
            for v in verified_turn_verdicts
            if int(v["spawn_step"]) > last_edit_step
            and int(v["spawn_step"]) > min_spawn_step
            and v["reply_fingerprint"] == fingerprint
            and (v["spawn_fingerprint"] is None or v["spawn_fingerprint"] == fingerprint)
        ]
        matching_verdicts.sort(key=lambda v: int(v["reply_step"]))
        latest_match = matching_verdicts[-1] if matching_verdicts else None

        max_rounds = max(1, int(settings.get("max_rounds", 4)))
        cycle_verdicts = [v for v in verified_turn_verdicts if int(v["spawn_step"]) > min_spawn_step]
        completed_rounds = len({v["sender"] for v in cycle_verdicts})
        blocks = int(state.get("gate_blocks", 0))

        # Honor max_rounds across BOTH proactive reviewer rounds AND Stop-hook blocks (per review cycle).
        if completed_rounds >= max_rounds or blocks >= max_rounds:
            save_state(st_path, state)
            return {}

        state["gate_blocks"] = blocks + 1
        save_state(st_path, state)

        all_verdicts = sorted(cycle_verdicts, key=lambda v: int(v["reply_step"]))
        latest_any = all_verdicts[-1] if all_verdicts else None
        rejected_lighter = [
            r
            for r in (scan.get("rejected_lighter_model_reviewers") or [])
            if int(r.get("step", -1)) > last_edit_step and int(r.get("step", -1)) > min_spawn_step
        ]
        latest_rejected = rejected_lighter[-1] if rejected_lighter else None

        if latest_match and not latest_match["passed"]:
            cause = (
                f"Latest hostile review FAILED on current code ({fingerprint}): "
                f"HIGH={latest_match['high']}, MEDIUM={latest_match['medium']}, "
                f"PLAN_GAPS={latest_match['plan_gaps']}, LOW={latest_match['low']}. "
                "Fix all HIGH, MEDIUM, and plan-gap findings (plus concrete low-risk LOWs on round 1), "
                "then run a fresh adversarial-reviewer subagent round."
            )
        elif latest_rejected and (
            latest_any is None or int(latest_rejected["step"]) > int(latest_any["spawn_step"])
        ):
            bad_m = latest_rejected.get("model") or "lighter model"
            cause = (
                f"Reviewer subagent launched with forbidden lighter model `{bad_m}` was REJECTED for current code ({fingerprint}). "
                "Code reviews MUST run on Gemini 4 Neon at minimum (never Hydrogen / `flash` / `flash_lite`). "
                "Lighter models are strictly for mechanical tasks only. Stage a fresh reviewer on Neon+."
            )
        elif latest_any:
            prev_fp = latest_any.get("spawn_fingerprint") or latest_any.get("reply_fingerprint") or "none"
            cause = (
                f"Code changed AFTER the previous review was launched/completed "
                f"(current fingerprint {fingerprint}, previous reviewed fingerprint {prev_fp}). "
                "You MUST stage a fresh adversarial-reviewer subagent round on the updated code."
            )
        else:
            cause = (
                f"No verified hostile adversarial-reviewer subagent verdict found for current code ({fingerprint})."
            )

        shown_files = ", ".join(code_files[:12])
        if len(code_files) > 12:
            shown_files += f", ... (+{len(code_files) - 12} more)"

        next_round = max(completed_rounds + 1, blocks + 1)
        reviewer_model = _effective_reviewer_model(settings)
        final_note = (
            " This is the FINAL allowed round before escalation; if blockers remain after this round, report them clearly to the user."
            if next_round >= max_rounds
            else ""
        )

        block_reason = (
            f"[ADVERSARIAL REVIEW GATE — STOP BLOCKED (round {next_round}/{max_rounds}; "
            f"completed reviewer rounds: {completed_rounds}, gate checks: {blocks + 1})]\n"
            f"Reason: {cause}\n"
            f"Changed code files ({len(code_files)}): {shown_files}\n"
            f"Docs excluded from gate: {len(changes['doc_files'])}\n\n"
            "Required action:\n"
            "1. Read the `adversarial-review` skill if you have not already.\n"
            "2. Ensure `adversarial-reviewer` subagent is defined (`define_subagent` with `Name: \"adversarial-reviewer\"`, `EnableWriteTools: true`) "
            f"and invoke a FRESH instance via `invoke_subagent` (`Model: \"{reviewer_model}\"` — MUST run on Gemini 4 Neon at minimum; NEVER `flash`, `flash_lite`, or `Hydrogen`).\n"
            "3. Include `[ADVERSARIAL_REVIEW_TASK]` in the prompt, along with the plan/spec source(s) (plan artifact path, user requirements, or spec file) and changed files / diff instructions.\n"
            "4. Wait for the subagent's reply containing its ```adversarial-review-verdict``` JSON block. Fix all HIGH, MEDIUM, and plan_gaps (plus sensible Round-1 LOWs) and re-run until HIGH == 0, MEDIUM == 0, and plan_gaps == 0."
            f"{final_note}"
        )
        return {
            "decision": "continue",
            "reason": block_reason,
        }

    return {}


def main() -> int:
    raw = ""
    ev: dict[str, Any] = {}
    try:
        raw = sys.stdin.read()
        ev = json.loads(raw) if raw.strip() else {}
    except Exception:
        fallback = {"decision": "allow"} if "PreToolUse" in raw else {}
        print(json.dumps(fallback, ensure_ascii=False))
        return 0

    event = str(ev.get("hookEventName") or "") if isinstance(ev, dict) else ""
    try:
        out = handle_event(ev)
        if not isinstance(out, dict):
            out = {"decision": "allow"} if event == "PreToolUse" else {}
        print(json.dumps(out, ensure_ascii=False))
    except Exception:
        # Fail open per Antigravity user-hook contract (explicit allow for PreToolUse).
        fallback = {"decision": "allow"} if event == "PreToolUse" else {}
        print(json.dumps(fallback, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
