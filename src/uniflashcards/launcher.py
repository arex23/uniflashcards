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
        parts = shlex.split(override.strip(), posix=not _is_windows())
        if _is_macos() and len(parts) == 1:
            expanded = Path(os.path.expanduser(parts[0]))
            if expanded.suffix.lower() == ".app" and (expanded.is_dir() or not expanded.is_file()):
                return ["open", "-a", str(expanded)]
        return parts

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
        app_bundles = (
            Path("/Applications/Anki.app"),
            Path.home() / "Applications" / "Anki.app",
        )
        for app_bundle in app_bundles:
            if app_bundle.is_dir():
                if shutil.which("open") or Path("/usr/bin/open").is_file():
                    return ["open", "-a", str(app_bundle)]
                for exe_name in ("Anki", "anki", "launcher"):
                    mac_bin = app_bundle / "Contents" / "MacOS" / exe_name
                    if mac_bin.is_file():
                        return [str(mac_bin)]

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
