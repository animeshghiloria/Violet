from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

DATA_DIR = Path(__file__).resolve().parent / "data"
DB_PATH = DATA_DIR / "violet.db"
AUDIT_LOG_PATH = DATA_DIR / "audit.jsonl"

_lock = threading.Lock()
_initialized = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


@contextmanager
def _connect():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB_PATH, check_same_thread=False)) as conn:
        conn.row_factory = sqlite3.Row
        with conn:
            yield conn


def init_db() -> None:
    """Create SQLite tables if they do not exist."""
    global _initialized
    with _lock:
        if _initialized:
            return
        with _connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    status TEXT NOT NULL,
                    tainted INTEGER NOT NULL DEFAULT 0,
                    detail_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS quota_usage (
                    day TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    requests INTEGER NOT NULL DEFAULT 0,
                    errors INTEGER NOT NULL DEFAULT 0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (day, provider, model)
                );
                CREATE TABLE IF NOT EXISTS provider_cooldown (
                    provider TEXT PRIMARY KEY,
                    until_ts REAL NOT NULL,
                    reason TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS cache (
                    namespace TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    PRIMARY KEY (namespace, key)
                );
                """
            )
        _initialized = True


def log_audit(
    event_type: str,
    detail: dict[str, Any],
    *,
    tier: str = "read_only",
    status: str = "ok",
    tainted: bool = False,
) -> None:
    """Record an action in both SQLite audit_log and append-only audit.jsonl."""
    init_db()
    ts = _utc_now()
    detail_json = json.dumps(detail, ensure_ascii=False, default=str)
    entry = {
        "ts": ts,
        "event_type": event_type,
        "tier": tier,
        "status": status,
        "tainted": tainted,
        "detail": detail,
    }
    with _lock:
        with _connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_log (ts, event_type, tier, status, tainted, detail_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts, event_type, tier, status, int(tainted), detail_json),
            )
        with AUDIT_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


def recent_audit(limit: int = 20) -> list[dict[str, Any]]:
    """Return the most recent audit log entries."""
    init_db()
    with _lock, _connect() as conn:
        rows = conn.execute(
            "SELECT ts, event_type, tier, status, tainted, detail_json FROM audit_log ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {
            "ts": r["ts"],
            "event_type": r["event_type"],
            "tier": r["tier"],
            "status": r["status"],
            "tainted": bool(r["tainted"]),
            "detail": json.loads(r["detail_json"]),
        }
        for r in rows
    ]


def record_usage(
    provider: str,
    model: str,
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    ok: bool = True,
) -> None:
    """Increment daily request/error/token counters for a provider."""
    init_db()
    day = _today()
    err_inc = 0 if ok else 1
    with _lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO quota_usage (day, provider, model, requests, errors, prompt_tokens, completion_tokens)
            VALUES (?, ?, ?, 1, ?, ?, ?)
            ON CONFLICT(day, provider, model) DO UPDATE SET
                requests = requests + 1,
                errors = errors + excluded.errors,
                prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                completion_tokens = completion_tokens + excluded.completion_tokens
            """,
            (day, provider, model, err_inc, prompt_tokens, completion_tokens),
        )


def set_cooldown(provider: str, seconds: float, reason: str) -> None:
    """Temporarily mark a provider unavailable (e.g. after a 429 rate limit)."""
    init_db()
    until_ts = time.time() + seconds
    with _lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO provider_cooldown (provider, until_ts, reason)
            VALUES (?, ?, ?)
            ON CONFLICT(provider) DO UPDATE SET
                until_ts = excluded.until_ts,
                reason = excluded.reason
            """,
            (provider, until_ts, reason),
        )


def get_cooldown(provider: str) -> tuple[bool, float, str]:
    """Return (active, remaining_seconds, reason) for a provider."""
    init_db()
    now = time.time()
    with _lock, _connect() as conn:
        row = conn.execute(
            "SELECT until_ts, reason FROM provider_cooldown WHERE provider = ?",
            (provider,),
        ).fetchone()
        if not row:
            return False, 0.0, ""
        remaining = row["until_ts"] - now
        if remaining <= 0:
            conn.execute("DELETE FROM provider_cooldown WHERE provider = ?", (provider,))
            return False, 0.0, ""
        return True, remaining, row["reason"]


def get_quota_summary(day: str | None = None) -> list[dict[str, Any]]:
    """Return today's (or given UTC day's) usage counters per provider and model."""
    init_db()
    target_day = day or _today()
    with _lock, _connect() as conn:
        rows = conn.execute(
            """
            SELECT provider, model, requests, errors, prompt_tokens, completion_tokens
            FROM quota_usage
            WHERE day = ?
            ORDER BY provider, model
            """,
            (target_day,),
        ).fetchall()
    return [dict(r) for r in rows]


def cache_get(namespace: str, key: str) -> Any | None:
    """Fetch a non-expired cached value or return None."""
    init_db()
    now = time.time()
    with _lock, _connect() as conn:
        row = conn.execute(
            "SELECT value_json, expires_at FROM cache WHERE namespace = ? AND key = ?",
            (namespace, key),
        ).fetchone()
        if not row:
            return None
        if row["expires_at"] <= now:
            conn.execute("DELETE FROM cache WHERE namespace = ? AND key = ?", (namespace, key))
            return None
        return json.loads(row["value_json"])


def cache_set(namespace: str, key: str, value: Any, ttl_seconds: int = 900) -> None:
    """Store a JSON-serializable value in the TTL cache."""
    init_db()
    expires_at = time.time() + ttl_seconds
    payload = json.dumps(value, ensure_ascii=False, default=str)
    with _lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO cache (namespace, key, value_json, expires_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(namespace, key) DO UPDATE SET
                value_json = excluded.value_json,
                expires_at = excluded.expires_at
            """,
            (namespace, key, payload, expires_at),
        )
