"""
SQLite User Authentication, Session Management, and Saved Sleep Assessment History.

Uses Python standard library scrypt password hashing and secure random session tokens.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "somniq.db"


def _get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    """Hash a password with scrypt and a random 16-byte salt."""
    if salt is None:
        salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return f"{salt.hex()}:{dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification of password against stored scrypt hash."""
    try:
        salt_hex, dk_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
        actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def init_db() -> None:
    """Initialize SQLite tables and seed a demo user if absent."""
    with _get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                label TEXT NOT NULL,
                inputs_json TEXT NOT NULL,
                predictions_json TEXT NOT NULL,
                drivers_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )

        existing = conn.execute("SELECT id FROM users WHERE email = ?", ("demo@somniq.ai",)).fetchone()
        if existing is None:
            now = datetime.now(timezone.utc).isoformat()
            cur = conn.execute(
                "INSERT INTO users (full_name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                ("Alex Morgan (Demo)", "demo@somniq.ai", hash_password("SomniQ2026!"), now),
            )
            demo_uid = cur.lastrowid
            sample_preds = [
                (
                    "Baseline Clinical Check",
                    {"age": 34, "bmi": 24.2, "dpq_fatigue": 0, "sbp_mean": 118, "diet_caffeine_mg": 120},
                    {
                        "trouble_sleeping_prob": 14.2,
                        "trouble_sleeping_tier": "Low",
                        "sleep_disorder_prob": 16.5,
                        "sleep_disorder_tier": "Low",
                        "short_sleep_prob": 31.8,
                        "short_sleep_tier": "Moderate",
                        "predicted_sleep_hours": 7.05,
                        "cluster_id": 3,
                        "cluster_name": "Active & Resilient Sleepers",
                    },
                    [],
                ),
                (
                    "High-Workload Week Check",
                    {"age": 34, "bmi": 26.8, "dpq_fatigue": 2, "sbp_mean": 132, "diet_caffeine_mg": 340},
                    {
                        "trouble_sleeping_prob": 42.6,
                        "trouble_sleeping_tier": "Moderate",
                        "sleep_disorder_prob": 29.4,
                        "sleep_disorder_tier": "Low",
                        "short_sleep_prob": 49.1,
                        "short_sleep_tier": "Moderate",
                        "predicted_sleep_hours": 6.62,
                        "cluster_id": 1,
                        "cluster_name": "High-Stress & Fatigued Sleepers",
                    },
                    [],
                ),
            ]
            for lbl, inp, pred, drv in sample_preds:
                conn.execute(
                    """
                    INSERT INTO assessments (user_id, label, inputs_json, predictions_json, drivers_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (demo_uid, lbl, json.dumps(inp), json.dumps(pred), json.dumps(drv), now),
                )


def create_user(full_name: str, email: str, password: str) -> Dict[str, Any]:
    """Register a new user account."""
    clean_email = email.strip().lower()
    clean_name = full_name.strip()
    if not clean_name:
        raise ValueError("Full name is required.")
    if "@" not in clean_email or "." not in clean_email.split("@")[-1]:
        raise ValueError("Please enter a valid email address.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")

    now = datetime.now(timezone.utc).isoformat()
    with _get_conn() as conn:
        exists = conn.execute("SELECT id FROM users WHERE email = ?", (clean_email,)).fetchone()
        if exists is not None:
            raise ValueError("An account with this email already exists.")
        cur = conn.execute(
            "INSERT INTO users (full_name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (clean_name, clean_email, hash_password(password), now),
        )
        uid = cur.lastrowid
    return {"id": uid, "full_name": clean_name, "email": clean_email, "created_at": now}


def authenticate_user(email: str, password: str) -> Optional[Dict[str, Any]]:
    """Verify credentials and return user dict if valid."""
    clean_email = email.strip().lower()
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (clean_email,)).fetchone()
        if row is None or not verify_password(password, row["password_hash"]):
            return None
        return {
            "id": row["id"],
            "full_name": row["full_name"],
            "email": row["email"],
            "created_at": row["created_at"],
        }


def create_session(user_id: int) -> str:
    """Create a persistent 7-day session token for a user."""
    token = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc)
    expires = now + timedelta(days=7)
    with _get_conn() as conn:
        conn.execute(
            "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (token, user_id, now.isoformat(), expires.isoformat()),
        )
    return token


def get_user_by_session(token: Optional[str]) -> Optional[Dict[str, Any]]:
    """Return user record for a valid non-expired session token."""
    if not token:
        return None
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT u.id, u.full_name, u.email, u.created_at, s.expires_at
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ?
            """,
            (token,),
        ).fetchone()
        if row is None:
            return None
        if datetime.fromisoformat(row["expires_at"]) < datetime.now(timezone.utc):
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            return None
        return {
            "id": row["id"],
            "full_name": row["full_name"],
            "email": row["email"],
            "created_at": row["created_at"],
        }


def delete_session(token: Optional[str]) -> None:
    if not token:
        return
    with _get_conn() as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))


def save_assessment(
    user_id: int,
    label: str,
    inputs: Dict[str, Any],
    predictions: Dict[str, Any],
    drivers: List[Dict[str, Any]],
) -> int:
    """Persist an ML sleep assessment for a user."""
    now = datetime.now(timezone.utc).isoformat()
    with _get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO assessments (user_id, label, inputs_json, predictions_json, drivers_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, label or "Sleep Risk Assessment", json.dumps(inputs), json.dumps(predictions), json.dumps(drivers), now),
        )
        return int(cur.lastrowid)


def list_assessments(user_id: int, limit: int = 30) -> List[Dict[str, Any]]:
    """Return recent saved assessments for a user."""
    with _get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, label, inputs_json, predictions_json, drivers_json, created_at
            FROM assessments
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "label": r["label"],
            "inputs": json.loads(r["inputs_json"]),
            "predictions": json.loads(r["predictions_json"]),
            "drivers": json.loads(r["drivers_json"]),
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def delete_assessment(user_id: int, assessment_id: int) -> bool:
    """Delete a saved assessment owned by user_id."""
    with _get_conn() as conn:
        cur = conn.execute(
            "DELETE FROM assessments WHERE id = ? AND user_id = ?",
            (assessment_id, user_id),
        )
        return cur.rowcount > 0
