"""Cross-platform detached launcher for Anki."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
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


def launch_anki(anki_cmd: str = "") -> bool:
    """Launch Anki in detached mode if an executable can be found."""
    resolved_anki = find_anki_command(anki_cmd)
    if resolved_anki is None:
        return False
    return launch_detached(resolved_anki)
