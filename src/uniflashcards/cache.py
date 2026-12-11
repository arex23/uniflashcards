"""SHA-256 content hashing, SQLite manifest, and atomic JSON deck caching."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
import threading
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from uniflashcards.models import CacheRecord, LectureDeck


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using streaming 64 KiB reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


class FlashcardCache:
    """Thread-safe local cache storing LectureDeck JSON files and a SQLite manifest."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.decks_dir = cache_dir / "decks"
        self.manifest_path = cache_dir / "manifest.sqlite"
        self._lock = threading.Lock()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.decks_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.manifest_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS cache_records (
                        sha256 TEXT PRIMARY KEY,
                        source_filename TEXT NOT NULL,
                        source_path TEXT NOT NULL,
                        total_pages INTEGER NOT NULL,
                        provider TEXT NOT NULL,
                        model TEXT NOT NULL,
                        preset TEXT NOT NULL,
                        cache_file TEXT NOT NULL,
                        card_count INTEGER NOT NULL,
                        created_at TEXT NOT NULL,
                        output_md_path TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS synced_notes (
                        md_path TEXT NOT NULL,
                        note_id INTEGER NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (md_path, note_id)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS synced_media (
                        anki_filename TEXT PRIMARY KEY,
                        sha256 TEXT NOT NULL,
                        source_path TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def _deck_path(self, sha256: str) -> Path:
        return self.decks_dir / f"{sha256}.json"

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> CacheRecord:
        return CacheRecord(
            sha256=row["sha256"],
            source_filename=row["source_filename"],
            source_path=row["source_path"],
            total_pages=row["total_pages"],
            provider=row["provider"],
            model=row["model"],
            preset=row["preset"],
            cache_file=row["cache_file"],
            card_count=row["card_count"],
            created_at=datetime.fromisoformat(row["created_at"]),
            output_md_path=row["output_md_path"],
        )

    def get_record(self, sha256: str) -> CacheRecord | None:
        """Return manifest record for `sha256`, or None if missing."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM cache_records WHERE sha256 = ?",
                    (sha256,),
                ).fetchone()
                return self._row_to_record(row) if row is not None else None
            finally:
                conn.close()

    def has_hash(self, sha256: str) -> bool:
        """Return True only if both the manifest row and cached JSON file exist."""
        record = self.get_record(sha256)
        if record is None:
            return False
        deck_path = Path(record.cache_file)
        if not deck_path.is_absolute():
            deck_path = self.cache_dir / deck_path
        return deck_path.is_file()

    def load_deck(self, sha256: str) -> LectureDeck | None:
        """Load and validate a cached LectureDeck by PDF SHA-256, or return None."""
        record = self.get_record(sha256)
        deck_path = Path(record.cache_file) if record is not None else self._deck_path(sha256)
        if not deck_path.is_absolute():
            deck_path = self.cache_dir / deck_path
        if not deck_path.is_file():
            return None
        try:
            raw_json = deck_path.read_text(encoding="utf-8")
            return LectureDeck.model_validate_json(raw_json)
        except Exception:
            return None

    def save_deck(
        self,
        deck: LectureDeck,
        source_path: Path,
        output_md_path: Path | None = None,
    ) -> CacheRecord:
        """Atomically persist a LectureDeck JSON file and upsert its SQLite manifest row."""
        sha256 = deck.source_sha256
        deck_file = self._deck_path(sha256)
        rel_cache_file = str(deck_file.relative_to(self.cache_dir))
        payload = deck.model_dump_json(indent=2) + "\n"

        with self._lock:
            self.decks_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                dir=self.decks_dir,
                prefix=f".{sha256}.",
                suffix=".tmp",
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(payload)
                    handle.flush()
                os.replace(tmp_path, deck_file)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

            record = CacheRecord(
                sha256=sha256,
                source_filename=source_path.name,
                source_path=str(source_path),
                total_pages=deck.total_pages,
                provider=deck.provider,
                model=deck.model,
                preset=deck.preset,
                cache_file=rel_cache_file,
                card_count=len(deck.cards),
                created_at=deck.created_at,
                output_md_path=str(output_md_path) if output_md_path is not None else None,
            )

            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO cache_records (
                        sha256, source_filename, source_path, total_pages,
                        provider, model, preset, cache_file, card_count,
                        created_at, output_md_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(sha256) DO UPDATE SET
                        source_filename = excluded.source_filename,
                        source_path = excluded.source_path,
                        total_pages = excluded.total_pages,
                        provider = excluded.provider,
                        model = excluded.model,
                        preset = excluded.preset,
                        cache_file = excluded.cache_file,
                        card_count = excluded.card_count,
                        created_at = excluded.created_at,
                        output_md_path = COALESCE(excluded.output_md_path, cache_records.output_md_path)
                    """,
                    (
                        record.sha256,
                        record.source_filename,
                        record.source_path,
                        record.total_pages,
                        record.provider,
                        record.model,
                        record.preset,
                        record.cache_file,
                        record.card_count,
                        record.created_at.isoformat(),
                        record.output_md_path,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

            return record

    def update_output_path(self, sha256: str, output_md_path: Path) -> None:
        """Update the recorded Markdown output path for a cached hash."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE cache_records SET output_md_path = ? WHERE sha256 = ?",
                    (str(output_md_path), sha256),
                )
                conn.commit()
            finally:
                conn.close()

    def list_records(self) -> list[CacheRecord]:
        """List all cache manifest entries ordered by most recently created."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM cache_records ORDER BY created_at DESC"
                ).fetchall()
                return [self._row_to_record(row) for row in rows]
            finally:
                conn.close()

    def get_synced_note_ids(self, md_path: Path) -> set[int]:
        """Return previously synced Anki note IDs recorded for `md_path`."""
        resolved = str(md_path.resolve())
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT note_id FROM synced_notes WHERE md_path = ?",
                    (resolved,),
                ).fetchall()
                return {int(row["note_id"]) for row in rows}
            finally:
                conn.close()

    def replace_synced_note_ids(self, md_path: Path, note_ids: Iterable[int]) -> None:
        """Replace the set of synced Anki note IDs tracked for `md_path`."""
        resolved = str(md_path.resolve())
        now_iso = datetime.now(timezone.utc).isoformat()
        unique_ids = sorted({int(nid) for nid in note_ids})
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM synced_notes WHERE md_path = ?", (resolved,))
                if unique_ids:
                    conn.executemany(
                        "INSERT INTO synced_notes (md_path, note_id, updated_at) VALUES (?, ?, ?)",
                        [(resolved, nid, now_iso) for nid in unique_ids],
                    )
                conn.commit()
            finally:
                conn.close()

    def get_synced_media_sha256(self, anki_filename: str) -> str | None:
        """Return the last uploaded SHA-256 digest for `anki_filename`, or None."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT sha256 FROM synced_media WHERE anki_filename = ?",
                    (anki_filename,),
                ).fetchone()
                return str(row["sha256"]) if row is not None else None
            finally:
                conn.close()

    def record_synced_media(
        self,
        anki_filename: str,
        sha256: str,
        source_path: Path,
    ) -> None:
        """Record the SHA-256 digest of a media asset uploaded to Anki."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO synced_media (anki_filename, sha256, source_path, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(anki_filename) DO UPDATE SET
                        sha256 = excluded.sha256,
                        source_path = excluded.source_path,
                        updated_at = excluded.updated_at
                    """,
                    (anki_filename, sha256, str(source_path), now_iso),
                )
                conn.commit()
            finally:
                conn.close()
