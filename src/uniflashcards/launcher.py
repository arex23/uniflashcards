"""Cross-platform detached launcher for Anki and Obsidian."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path


def _is_windows() -> bool:
    return sys.platform.startswith("win")


def _is_macos() -> bool:
    return sys.platform == "darwin"


def find_anki_command(override: str = "") -> list[str] | None:
    """Resolve the Anki executable command across Linux, Windows, and macOS."""
    if override.strip():
        return shlex.split(override.strip(), posix=not _is_windows())

    on_path = shutil.which("anki")
    if on_path:
        return [on_path]

    if _is_windows():
        candidates: list[Path] = []
        for env_var, rel in (
            ("LOCALAPPDATA", "Programs/Anki/anki.exe"),
            ("PROGRAMFILES", "Anki/anki.exe"),
            ("PROGRAMFILES(X86)", "Anki/anki.exe"),
        ):
            base = os.environ.get(env_var, "").strip()
            if base:
                candidates.append(Path(base) / rel)
        for candidate in candidates:
            if candidate.is_file():
                return [str(candidate)]
    elif _is_macos():
        mac_bin = Path("/Applications/Anki.app/Contents/MacOS/anki")
        if mac_bin.is_file():
            return [str(mac_bin)]
        if Path("/Applications/Anki.app").exists():
            return ["open", "-a", "Anki"]

    return None


def build_obsidian_uri(vault_path: Path | None, target_file: Path | None = None) -> str:
    """Build an `obsidian://open?...` URI for a vault (and optional note inside it)."""
    if vault_path is None:
        return ""

    params: dict[str, str] = {"vault": vault_path.name}
    if target_file is not None:
        try:
            rel = target_file.resolve().relative_to(vault_path.resolve())
            params["file"] = rel.as_posix()
        except ValueError:
            pass

    query = urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
    return f"obsidian://open?{query}"


def launch_detached(cmd: list[str]) -> bool:
    """Spawn a detached background process without blocking or inheriting stdio."""
    if not cmd:
        return False
    try:
        kwargs: dict[str, object] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
        }
        if _is_windows():
            flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0
            )
            kwargs["creationflags"] = flags
        else:
            kwargs["start_new_session"] = True
        subprocess.Popen(cmd, **kwargs)  # type: ignore[arg-type]
        return True
    except Exception:
        return False


def open_uri_detached(uri: str) -> bool:
    """Open a custom URI (such as `obsidian://...`) via the OS handler without blocking."""
    if not uri:
        return False
    try:
        if _is_windows() and hasattr(os, "startfile"):
            os.startfile(uri)  # type: ignore[attr-defined]
            return True
        if _is_macos():
            return launch_detached(["open", uri])
        xdg = shutil.which("xdg-open")
        if xdg:
            return launch_detached([xdg, uri])
        return False
    except Exception:
        return False


def launch_anki_and_obsidian(
    vault_path: Path | None,
    *,
    anki_cmd: str = "",
    obsidian_cmd: str = "",
    delay_seconds: float = 1.5,
) -> dict[str, bool]:
    """Launch Anki first, then open Obsidian vault in detached mode."""
    anki_started = False
    resolved_anki = find_anki_command(anki_cmd)
    if resolved_anki is not None:
        anki_started = launch_detached(resolved_anki)

    if anki_started and delay_seconds > 0:
        time.sleep(delay_seconds)

    obsidian_started = False
    if obsidian_cmd.strip():
        cmd = shlex.split(obsidian_cmd.strip(), posix=not _is_windows())
        if vault_path is not None and not any(str(vault_path) in part for part in cmd):
            uri = build_obsidian_uri(vault_path)
            if uri:
                cmd.append(uri)
        obsidian_started = launch_detached(cmd)
    else:
        uri = build_obsidian_uri(vault_path)
        if uri:
            obsidian_started = open_uri_detached(uri)

    return {"anki": anki_started, "obsidian": obsidian_started}
