"""Verify public-repository hygiene rules (no weights, game data, >5MB files, or secrets)."""
from __future__ import annotations

from pathlib import Path
import importlib.util


def _load_hygiene_module():
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_repo_hygiene.py"
    spec = importlib.util.spec_from_file_location("check_repo_hygiene", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_repo_hygiene_passes() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    mod = _load_hygiene_module()
    violations = mod.check_repo(repo_root)
    assert violations == [], "Repository hygiene violations:\n" + "\n".join(violations)


def test_hygiene_flags_personal_info_in_csharp_sources(tmp_path: Path) -> None:
    """C# mod sources must be scanned too (home paths in any OS form, emails)."""
    mod = _load_hygiene_module()
    (tmp_path / "Mod.cs").write_text(
        '// built from /home/alice/sts2\n'
        'const string Dir = @"C:\\Users\\alice\\mods";\n'
        '// contact: someone@example.com\n',
        encoding="utf-8",
    )
    (tmp_path / "Clean.cs").write_text('const string Dir = "/path/to/game";\n', encoding="utf-8")
    violations = mod.check_repo(tmp_path)
    kinds = {v.split("]")[0].lstrip("[") for v in violations}
    assert {"personal_linux_home", "personal_windows_home", "email_address"} <= kinds
    assert not any("Clean.cs" in v for v in violations)
