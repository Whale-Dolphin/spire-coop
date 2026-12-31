"""Offline installer shared by the Windows and Apple Silicon player bundles."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP / "src"))
from spirecoop_launcher import app_data_root, verify
from spire_coop.mod_bridge.mod_installer import (
    ensure_mod_installed_or_updated, inspect_mod_install, install_host_addon,
    _find_manifest_in_dir,
)


def check_game(game_dir, mode):
    if mode not in ("workshop", "full"):
        raise ValueError("Extract the entire official ZIP again (invalid install mode).")
    state = inspect_mod_install(game_dir)
    if not state.game_root or not state.mods_dir:
        raise RuntimeError("Game not found. Install Slay the Spire 2 in Steam or pass --game-dir.")
    if state.spirecoop_workshop:
        found = _find_manifest_in_dir(state.spirecoop_workshop, "SpireCoop")
        if not found or not (found[0] / "SpireCoop.dll").is_file():
            raise RuntimeError("Incomplete Workshop download. Wait for Steam to finish downloading SpireCoop.")
        if state.spirecoop_local:
            raise RuntimeError("Duplicate Mod. Keep only the Workshop copy of SpireCoop, then retry.")
    elif mode == "workshop":
        raise RuntimeError("SpireCoop Workshop Mod not found. Subscribe in Steam, wait for the download, then retry.")
    if not state.baselib_present:
        raise RuntimeError("BaseLib not found. Subscribe to BaseLib in Steam, finish downloading it and retry.")
    return state


def install(root, game_dir):
    bundle = APP.parent
    mode = (bundle / "install-mode.txt").read_text(encoding="utf-8").strip()
    print("[3/5] Checking Steam, BaseLib and SpireCoop...", flush=True)
    state = check_game(game_dir, mode)
    manifest = json.loads((APP / "manifest.json").read_text(encoding="utf-8-sig"))
    print("[4/5] Checking WC580 and win model, repairing local files...", flush=True)
    actor = bundle / "models" / (manifest["sha256"] + ".pt")
    verify(actor, manifest["sha256"])
    verify(APP / "critic.pt", manifest["critic_sha256"])
    verify(APP / "SpireCoop.zip", manifest["mod_sha256"])
    for ext in ("dll", "json"):
        verify(APP / "host" / ("SpireCoopHost." + ext), manifest["host_" + ext + "_sha256"])
    models = root / "models"
    models.mkdir(parents=True, exist_ok=True)
    dest = models / actor.name
    app = root / "app"
    if app.is_symlink() or app.is_junction():
        raise RuntimeError("Unexpected linked app folder")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "app"
        shutil.copytree(APP, stage, ignore=shutil.ignore_patterns("__pycache__"))
        staged_actor = Path(tmp) / actor.name
        shutil.copyfile(actor, staged_actor)
        verify(staged_actor, manifest["sha256"])
        verify(stage / "critic.pt", manifest["critic_sha256"])
        print("[5/5] Installing the host add-on or local Mod...", flush=True)
        if state.spirecoop_workshop:
            if not install_host_addon(stage, manifest, state.game_root):
                raise RuntimeError("Host add-on not installed. Check Steam downloads and retry.")
        else:
            result = ensure_mod_installed_or_updated(
                dict(manifest, mod_url=(stage / "SpireCoop.zip").as_uri()),
                explicit_game_dir=state.game_root, auto_install=True,
            )
            if result not in ("installed", "updated", "up_to_date"):
                raise RuntimeError(f"Mod install failed ({result}). Close the game and retry.")
        os.replace(staged_actor, dest)
        old = Path(tmp) / "previous"
        if app.exists():
            os.replace(app, old)
        try:
            os.replace(stage, app)
        except BaseException:
            if old.exists():
                os.replace(old, app)
            raise
    print("Restart the game. Enable BaseLib and SpireCoop" +
          (" and SpireCoop Host." if state.spirecoop_workshop else "."), flush=True)


def diagnose(root, game_dir):
    # No file paths, personal identifiers, raw logs, saves or network requests in this report.
    rows = ["SpireCoop local diagnostics"]
    def check(label, op):
        try:
            rows.append(label + ": " + str(op() or "OK"))
        except Exception as exc:
            rows.append(label + ": FAILED (" + type(exc).__name__ + ")")
    def runtime():
        import torch, numpy
        if sys.platform == "win32":
            import onnx, onnxruntime
            return "torch " + torch.__version__ + ", " + ", ".join(onnxruntime.get_available_providers())
        return f"torch {torch.__version__}, MPS available={torch.backends.mps.is_available()}"
    def game():
        state = inspect_mod_install(game_dir)
        if not state.game_root:
            return "NOT FOUND"
        host = state.mods_dir / "SpireCoopHost"
        installed = all((host / ("SpireCoopHost." + ext)).is_file() for ext in ("dll", "json"))
        return f"BaseLib={state.baselib_present} Workshop={bool(state.spirecoop_workshop)} local={bool(state.spirecoop_local)} Host={installed}"
    def metadata():
        data = json.loads((root / "installed.json").read_text(encoding="utf-8-sig"))
        return f"{data['version']} protocol={data.get('protocol_registered')}"
    def connection():
        from spire_coop.mod_bridge.protocol import WireMessageType as M, encode_message, read_envelope
        import asyncio
        async def ping():
            reader, writer = await asyncio.open_connection("127.0.0.1", 19042)
            try:
                writer.write(encode_message(M.PING, {"ts_ms": 1}))
                await writer.drain()
                reply = await read_envelope(reader)
                return "PONG" if reply and reply.msg_type == M.PONG else "unexpected response"
            finally:
                writer.close()
        try:
            return asyncio.run(asyncio.wait_for(ping(), 2))
        except OSError:
            return "offline (start AI in game)"
    check("Install", metadata)
    check("Runtime", runtime)
    check("Game files", game)
    try:
        info = json.loads((root / "app" / "manifest.json").read_text(encoding="utf-8-sig"))
        check("WC580", lambda: verify(root / "models" / (info["sha256"] + ".pt"), info["sha256"]))
        check("Critic", lambda: verify(root / "app" / "critic.pt", info["critic_sha256"]))
    except (OSError, ValueError):
        rows.append("App manifest missing or damaged")
    check("Game tables", lambda: "ready" if all((root / "vocab" / f).exists() for f in ("vocab.json","catalog.json")) else "open game at main menu")
    check("AI service", connection)
    text = "\n".join(rows) + "\n"
    print(text)
    (root / "diagnostics.txt").write_text(text, encoding="utf-8")
    print("Saved locally to SpireCoop/diagnostics.txt. Nothing was uploaded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--game-dir", type=Path)
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    try:
        (diagnose if args.diagnose else install)(app_data_root(), args.game_dir)
    except Exception as exc:
        print(f"[SpireCoop] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
