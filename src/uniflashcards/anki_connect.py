"""Zero-dependency AnkiConnect JSON-RPC v6 client and Anki auto-launch helper."""

from __future__ import annotations

import base64
import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from uniflashcards.launcher import launch_anki


ANKICONNECT_ADDON_CODE = "2055492159"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class AnkiConnectError(RuntimeError):
    """Raised when AnkiConnect returns an error or malformed response."""


class AnkiConnectionError(AnkiConnectError):
    """Raised when AnkiConnect cannot be reached over HTTP."""


class AnkiConnectClient:
    """Minimal HTTP JSON-RPC v6 client for the AnkiConnect add-on."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:8765",
        *,
        api_key: str = "",
        timeout: float = 15.0,
    ) -> None:
        self.url = url.strip() or "http://127.0.0.1:8765"
        self.api_key = api_key.strip()
        self.timeout = float(timeout)

        hostname = (urllib.parse.urlparse(self.url).hostname or "").lower()
        if hostname in _LOOPBACK_HOSTS:
            self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        else:
            self._opener = urllib.request.build_opener()

    def _invoke_raw(
        self,
        action: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        payload: dict[str, Any] = {"action": action, "version": 6}
        if params:
            payload["params"] = params
        if self.api_key:
            payload["key"] = self.api_key

        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        effective_timeout = self.timeout if timeout is None else float(timeout)

        try:
            with self._opener.open(request, timeout=effective_timeout) as response:
                raw_bytes = response.read()
        except urllib.error.HTTPError as exc:
            raise AnkiConnectionError(
                f"AnkiConnect HTTP {exc.code} from {self.url} during '{action}': {exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            raise AnkiConnectionError(
                f"Could not connect to AnkiConnect at {self.url}: {exc}"
            ) from exc

        try:
            decoded = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AnkiConnectError(
                f"Invalid JSON returned by AnkiConnect for '{action}': {exc}"
            ) from exc

        if not isinstance(decoded, dict) or "error" not in decoded or "result" not in decoded:
            raise AnkiConnectError(
                f"Malformed AnkiConnect response for '{action}': {decoded!r}"
            )

        if decoded["error"] is not None:
            raise AnkiConnectError(f"AnkiConnect '{action}' failed: {decoded['error']}")

        return decoded["result"]

    def invoke(self, action: str, **params: Any) -> Any:
        """Invoke an arbitrary AnkiConnect v6 action and return its result."""
        return self._invoke_raw(action, params or None)

    def version(self, *, timeout: float | None = None) -> int:
        """Return the AnkiConnect API version integer."""
        return int(self._invoke_raw("version", timeout=timeout))

    def ping(self, *, timeout: float = 2.0) -> bool:
        """Return True if AnkiConnect responds, or False if unreachable."""
        try:
            self.version(timeout=timeout)
            return True
        except AnkiConnectionError:
            return False

    def create_deck(self, deck_name: str) -> int:
        """Create an Anki deck (including parent::child hierarchy) if absent."""
        return int(self.invoke("createDeck", deck=deck_name))

    def model_names(self) -> list[str]:
        """List available Anki note type names."""
        result = self.invoke("modelNames")
        return [str(name) for name in result]

    def model_field_names(self, model_name: str) -> list[str]:
        """List field names configured on `model_name`."""
        result = self.invoke("modelFieldNames", modelName=model_name)
        return [str(name) for name in result]

    def store_media_file(self, filename: str, data: bytes) -> str:
        """Upload binary media bytes into Anki's `collection.media` folder."""
        encoded = base64.b64encode(data).decode("ascii")
        result = self.invoke("storeMediaFile", filename=filename, data=encoded)
        return str(result) if result is not None else filename

    def notes_info(self, note_ids: list[int]) -> list[dict[str, Any]]:
        """Fetch metadata and current fields for the requested Anki note IDs."""
        if not note_ids:
            return []
        result = self.invoke("notesInfo", notes=note_ids)
        return list(result) if result else []

    def cards_info(self, card_ids: list[int]) -> list[dict[str, Any]]:
        """Fetch card metadata (including `deckName`) for the requested card IDs."""
        if not card_ids:
            return []
        result = self.invoke("cardsInfo", cards=card_ids)
        return list(result) if result else []

    def add_note(
        self,
        *,
        deck_name: str,
        model_name: str,
        fields: dict[str, str],
        tags: list[str],
    ) -> int:
        """Create a new note in Anki and return its numeric note ID."""
        note_payload = {
            "deckName": deck_name,
            "modelName": model_name,
            "fields": fields,
            "options": {
                "allowDuplicate": True,
                "duplicateScope": "deck",
            },
            "tags": tags,
        }
        result = self.invoke("addNote", note=note_payload)
        if result is None:
            raise AnkiConnectError("AnkiConnect 'addNote' returned null note ID.")
        return int(result)

    def update_note_fields(self, note_id: int, fields: dict[str, str]) -> None:
        """Update field HTML contents of an existing Anki note."""
        self.invoke("updateNoteFields", note={"id": note_id, "fields": fields})

    def add_tags(self, note_ids: list[int], tags: list[str]) -> None:
        """Add space-separated tags to the given Anki notes."""
        if not note_ids or not tags:
            return
        self.invoke("addTags", notes=note_ids, tags=" ".join(tags))

    def remove_tags(self, note_ids: list[int], tags: list[str]) -> None:
        """Remove space-separated tags from the given Anki notes."""
        if not note_ids or not tags:
            return
        self.invoke("removeTags", notes=note_ids, tags=" ".join(tags))

    def change_deck(self, card_ids: list[int], deck_name: str) -> None:
        """Move Anki cards into `deck_name`."""
        if not card_ids:
            return
        self.invoke("changeDeck", cards=card_ids, deck=deck_name)

    def delete_notes(self, note_ids: list[int]) -> None:
        """Delete Anki notes (and their cards) by note ID."""
        if not note_ids:
            return
        self.invoke("deleteNotes", notes=note_ids)

    def sync_ankiweb(self) -> None:
        """Trigger Anki's built-in AnkiWeb synchronization."""
        self.invoke("sync")


def ensure_anki_connected(
    client: AnkiConnectClient,
    *,
    auto_launch: bool = True,
    anki_cmd: str = "",
    wait_timeout: float = 20.0,
    poll_interval: float = 0.5,
) -> bool:
    """Ensure AnkiConnect is reachable, optionally launching Anki and polling until ready.

    Returns True if Anki was auto-launched during this check, False if already running.
    """
    if client.ping():
        return False

    if not auto_launch:
        raise AnkiConnectionError(
            f"AnkiConnect is not reachable at {client.url}. "
            f"Open Anki with the AnkiConnect add-on ({ANKICONNECT_ADDON_CODE}) installed and retry."
        )

    if not launch_anki(anki_cmd):
        raise AnkiConnectionError(
            f"AnkiConnect is not reachable at {client.url} and the Anki executable could not be found. "
            f"Launch Anki manually (with AnkiConnect add-on {ANKICONNECT_ADDON_CODE}) or set `anki_cmd` in config.toml."
        )

    deadline = time.monotonic() + max(0.0, wait_timeout)
    while True:
        if client.ping():
            return True
        if time.monotonic() >= deadline:
            break
        time.sleep(max(0.05, poll_interval))

    raise AnkiConnectionError(
        f"Launched Anki, but AnkiConnect did not respond at {client.url} within {wait_timeout:.0f}s. "
        f"Verify that AnkiConnect (add-on {ANKICONNECT_ADDON_CODE}) is installed and listening on {client.url}."
    )
