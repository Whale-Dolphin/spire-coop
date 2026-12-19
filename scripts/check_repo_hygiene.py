#!/usr/bin/env python3
"""Public-repository hygiene and sanitization guardrail for `spire-coop`.

Fails with exit code 1 if ANY tracked or untracked non-ignored file violates
public-release rules:
  1. Forbidden extensions: weights (`.pt`, `.pth`, `.ckpt`, `.e2ew`, `.safetensors`,
     `.pt.zst`, `.zst`, `.bin`, `.onnx`, `.pkl`), game/host binaries (`.dll`, `.exe`,
     `.so`, `.dylib`, `.pck`, `.pdb`), runtime logs/outputs (`.jsonl`, `.log`, `.pid`,
     `.tar`, `.tar.gz`, `.zip`).
  2. Forbidden filenames / paths: `catalog.json`, `vocab.json`, `fair-localization-*.json`,
     `host/out/`, `g4_outputs/`, `g4_session.txt`, `__pycache__/`.
  3. Maximum file size: strictly <= 5 MB (5 * 1024 * 1024 bytes).
  4. Secrets & personal info: personal `/Users/<name>`, `/home/<name>/`, `C:\\Users\\<name>` paths,
     bearer/proxy/API tokens, emails, or hardcoded Colab session IDs (Python, docs, configs and C# mod sources).

Usage:
    python3 scripts/check_repo_hygiene.py
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MiB

FORBIDDEN_EXTS = {
    ".pt",
    ".pth",
    ".ckpt",
    ".e2ew",
    ".safetensors",
    ".zst",
    ".bin",
    ".onnx",
    ".pkl",
    ".pickle",
    ".dll",
    ".exe",
    ".so",
    ".dylib",
    ".pck",
    ".pdb",
    ".jsonl",
    ".log",
    ".pid",
    ".tar",
    ".tgz",
    ".zip",
}

FORBIDDEN_SUFFIXES = (".pt.zst", ".tar.gz", ".jsonl.zst")

FORBIDDEN_NAMES = {
    "catalog.json",
    "vocab.json",
    "g4_session.txt",
}

FORBIDDEN_DIR_SEGMENTS = {
    "g4_outputs",
    "__pycache__",
    "checkpoints",
    "weights",
}

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("personal_mac_path", re.compile(r"/Users/[A-Za-z0-9_.-]+")),
    ("personal_linux_home", re.compile(r"/home/[A-Za-z0-9_.-]+/")),
    ("personal_windows_home", re.compile(r"[A-Za-z]:\\{1,2}Users\\{1,2}[A-Za-z0-9_.-]+", re.I)),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")),
    ("api_key_openai", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("api_key_github", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("api_key_google", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("oauth_token_google", re.compile(r"\bya29\.[0-9A-Za-z_-]{20,}\b")),
    ("wandb_key", re.compile(r"\bwandb_v1_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("colab_session_id", re.compile(r"\bm-s-[a-z0-9]{8,}\b")),
    ("hardcoded_bearer", re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]{20,}")),
    ("hardcoded_proxy_token", re.compile(r"X-Colab-Runtime-Proxy-Token\s*[:=]\s*[A-Za-z0-9._~+/=-]{16,}", re.I)),
)

TEXT_EXTS = {
    ".py",
    ".sh",
    ".md",
    ".txt",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".env",
    ".cfg",
    ".ini",
    # C# mod sources and build/config files are scanned too.
    ".cs",
    ".csproj",
    ".sln",
    ".props",
    ".targets",
    ".config",
    ".ps1",
    ".template",
}


def iter_candidate_files(repo_root: Path) -> list[Path]:
    """Return all tracked + non-ignored untracked files via `git ls-files` (falls back to walk)."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            capture_output=True,
            check=True,
        )
        rels = [p for p in proc.stdout.decode("utf-8", errors="replace").split("\0") if p]
        return [repo_root / r for r in rels if (repo_root / r).is_file()]
    except Exception:
        out: list[Path] = []
        for p in sorted(repo_root.rglob("*")):
            if ".git" in p.parts:
                continue
            if p.is_file():
                out.append(p)
        return out


def check_repo(repo_root: Path) -> list[str]:
    violations: list[str] = []
    self_rel = Path("scripts/check_repo_hygiene.py")

    for p in iter_candidate_files(repo_root):
        rel = p.relative_to(repo_root)
        rel_str = rel.as_posix()
        name_lower = p.name.lower()

        # 1. Forbidden directories / paths
        if any(seg in FORBIDDEN_DIR_SEGMENTS for seg in rel.parts):
            violations.append(f"[FORBIDDEN_DIR] {rel_str}")
        if "host/out/" in rel_str or rel_str.startswith("host/out"):
            violations.append(f"[HOST_BUILD_ARTIFACT] {rel_str}")

        # 2. Forbidden filenames / extensions
        if name_lower in FORBIDDEN_NAMES or name_lower.startswith("fair-localization-"):
            violations.append(f"[FORBIDDEN_FILENAME] {rel_str}")
        if p.suffix.lower() in FORBIDDEN_EXTS or any(name_lower.endswith(s) for s in FORBIDDEN_SUFFIXES):
            violations.append(f"[FORBIDDEN_EXTENSION] {rel_str}")

        # 3. File size limit (5 MB)
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        if sz > MAX_FILE_BYTES:
            violations.append(f"[FILE_TOO_LARGE] {rel_str}: {sz / (1024 * 1024):.2f} MB > 5.00 MB")

        # 4. Content scan for personal paths / secrets
        if rel == self_rel or rel == Path("docs/SECURITY_REVIEW.md") or rel == Path("tests/test_repo_hygiene.py"):
            continue
        if p.suffix.lower() in TEXT_EXTS or p.name in {"LICENSE", "NOTICE", ".gitignore"}:
            try:
                content = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for pat_name, pat in SECRET_PATTERNS:
                m = pat.search(content)
                if m:
                    line_no = content.count("\n", 0, m.start()) + 1
                    violations.append(f"[{pat_name}] {rel_str}:{line_no} matched {m.group(0)[:48]!r}")

    return violations


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    violations = check_repo(repo_root)
    if violations:
        print(f"FAIL: {len(violations)} repository hygiene violation(s) found:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    files = iter_candidate_files(repo_root)
    print(f"OK: {len(files)} files checked; 0 hygiene/security violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
