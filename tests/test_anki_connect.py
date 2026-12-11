"""Tests for AnkiConnect v6 HTTP client, proxy bypass, error handling, and Anki auto-launch."""

from __future__ import annotations

import base64
import io
import json
import urllib.error
import urllib.request
from typing import Any

import pytest

from uniflashcards.anki_connect import (
    ANKICONNECT_ADDON_CODE,
    AnkiConnectClient,
    AnkiConnectError,
    AnkiConnectionError,
    ensure_anki_connected,
)


class _FakeHttpResponse:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_client_localhost_bypasses_proxy_and_remote_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_handlers: list[tuple[Any, ...]] = []

    def fake_build_opener(*handlers: Any) -> object:
        seen_handlers.append(handlers)
        return object()

    monkeypatch.setattr(urllib.request, "build_opener", fake_build_opener)

    AnkiConnectClient("http://127.0.0.1:8765")
    AnkiConnectClient("http://localhost:8765")
    AnkiConnectClient("http://[::1]:8765")
    AnkiConnectClient("http://192.168.1.50:8765")

    assert len(seen_handlers[0]) == 1 and isinstance(seen_handlers[0][0], urllib.request.ProxyHandler)
    assert len(seen_handlers[1]) == 1 and isinstance(seen_handlers[1][0], urllib.request.ProxyHandler)
    assert len(seen_handlers[2]) == 1 and isinstance(seen_handlers[2][0], urllib.request.ProxyHandler)
    assert seen_handlers[3] == ()


def test_client_json_rpc_payload_api_key_media_and_short_circuits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_requests: list[tuple[dict[str, Any], float]] = []

    class FakeOpener:
        def open(self, req: urllib.request.Request, timeout: float = 0.0) -> _FakeHttpResponse:
            body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
            recorded_requests.append((body, timeout))
            action = body["action"]
            if action == "version":
                resp = {"result": 6, "error": None}
            elif action == "storeMediaFile":
                resp = {"result": body["params"]["filename"], "error": None}
            elif action == "addNote":
                resp = {"result": 4242, "error": None}
            else:
                resp = {"result": None, "error": None}
            return _FakeHttpResponse(json.dumps(resp).encode("utf-8"))

    client = AnkiConnectClient("http://127.0.0.1:8765", api_key="secret123", timeout=9.0)
    monkeypatch.setattr(client, "_opener", FakeOpener())

    assert client.version() == 6
    assert recorded_requests[-1][0] == {"action": "version", "version": 6, "key": "secret123"}
    assert recorded_requests[-1][1] == 9.0

    raw_bytes = b"\x89PNG\r\n\x1a\nhello"
    stored_name = client.store_media_file("slide_01.png", raw_bytes)
    assert stored_name == "slide_01.png"
    assert recorded_requests[-1][0]["params"] == {
        "filename": "slide_01.png",
        "data": base64.b64encode(raw_bytes).decode("ascii"),
    }

    note_id = client.add_note(
        deck_name="Bio::01",
        model_name="Basic",
        fields={"Front": "Q?", "Back": "A"},
        tags=["bio"],
    )
    assert note_id == 4242
    assert recorded_requests[-1][0]["params"]["note"]["options"]["allowDuplicate"] is True

    # Empty lists short-circuit without HTTP calls
    prev_count = len(recorded_requests)
    assert client.notes_info([]) == []
    assert client.cards_info([]) == []
    client.add_tags([], ["tag"])
    client.add_tags([1], [])
    client.remove_tags([], ["tag"])
    client.change_deck([], "Bio")
    client.delete_notes([])
    assert len(recorded_requests) == prev_count


def test_client_errors_and_malformed_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    client = AnkiConnectClient("http://127.0.0.1:8765")

    class RefusedOpener:
        def open(self, req: urllib.request.Request, timeout: float = 0.0) -> Any:
            raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr(client, "_opener", RefusedOpener())
    assert client.ping() is False
    with pytest.raises(AnkiConnectionError, match="Could not connect"):
        client.version()

    class ErrorPayloadOpener:
        def __init__(self, raw: bytes) -> None:
            self._raw = raw

        def open(self, req: urllib.request.Request, timeout: float = 0.0) -> _FakeHttpResponse:
            return _FakeHttpResponse(self._raw)

    monkeypatch.setattr(
        client,
        "_opener",
        ErrorPayloadOpener(json.dumps({"result": None, "error": "model was not found"}).encode()),
    )
    with pytest.raises(AnkiConnectError, match="model was not found"):
        client.model_field_names("Missing")

    monkeypatch.setattr(client, "_opener", ErrorPayloadOpener(b"not-json"))
    with pytest.raises(AnkiConnectError, match="Invalid JSON"):
        client.version()

    monkeypatch.setattr(client, "_opener", ErrorPayloadOpener(b'{"unexpected": 1}'))
    with pytest.raises(AnkiConnectError, match="Malformed AnkiConnect response"):
        client.version()


def test_ensure_anki_connected_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    client = AnkiConnectClient("http://127.0.0.1:8765")

    # 1. Already running -> returns False without launching
    monkeypatch.setattr(client, "ping", lambda timeout=2.0: True)
    launched_calls: list[str] = []
    monkeypatch.setattr("uniflashcards.anki_connect.launch_anki", lambda cmd="": launched_calls.append(cmd) or True)
    assert ensure_anki_connected(client, auto_launch=True) is False
    assert launched_calls == []

    # 2. Unreachable and auto_launch=False -> clear AnkiConnectionError
    monkeypatch.setattr(client, "ping", lambda timeout=2.0: False)
    with pytest.raises(AnkiConnectionError, match=ANKICONNECT_ADDON_CODE):
        ensure_anki_connected(client, auto_launch=False)

    # 3. Unreachable and executable missing -> clear AnkiConnectionError
    monkeypatch.setattr("uniflashcards.anki_connect.launch_anki", lambda cmd="": False)
    with pytest.raises(AnkiConnectionError, match=ANKICONNECT_ADDON_CODE):
        ensure_anki_connected(client, auto_launch=True)

    # 4. Launches Anki and succeeds after polling
    attempts = [0]

    def fake_ping_eventual(timeout: float = 2.0) -> bool:
        attempts[0] += 1
        return attempts[0] >= 3

    monkeypatch.setattr(client, "ping", fake_ping_eventual)
    monkeypatch.setattr("uniflashcards.anki_connect.launch_anki", lambda cmd="": True)
    monkeypatch.setattr("uniflashcards.anki_connect.time.sleep", lambda _: None)
    assert ensure_anki_connected(client, auto_launch=True, wait_timeout=5.0, poll_interval=0.05) is True
    assert attempts[0] == 3

    # 5. Launches Anki but times out
    monkeypatch.setattr(client, "ping", lambda timeout=2.0: False)
    now = [0.0]

    def fake_monotonic() -> float:
        now[0] += 0.6
        return now[0]

    monkeypatch.setattr("uniflashcards.anki_connect.time.monotonic", fake_monotonic)
    with pytest.raises(AnkiConnectionError, match=ANKICONNECT_ADDON_CODE):
        ensure_anki_connected(client, auto_launch=True, wait_timeout=1.0, poll_interval=0.1)
