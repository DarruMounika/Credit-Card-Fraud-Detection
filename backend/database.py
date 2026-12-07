"""SQLite persistence for non-sensitive analysis summary metadata."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).with_name("fraudlens.db")


def connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize() -> None:
    with connect() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS analysis_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                kind TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                flagged_count INTEGER NOT NULL,
                threshold REAL NOT NULL,
                precision REAL,
                recall REAL,
                false_positive_rate REAL,
                average_precision REAL,
                created_at TEXT NOT NULL
            )
        """)


def save_run(filename: str, kind: str, row_count: int, flagged_count: int,
             threshold: float, metrics: dict | None = None) -> int:
    metrics = metrics or {}
    with connect() as connection:
        cursor = connection.execute("""
            INSERT INTO analysis_runs (
                filename, kind, row_count, flagged_count, threshold,
                precision, recall, false_positive_rate, average_precision, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            filename, kind, row_count, flagged_count, threshold,
            metrics.get("precision"), metrics.get("recall"),
            metrics.get("falsePositiveRate"), metrics.get("averagePrecision"),
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ))
        return int(cursor.lastrowid)


def list_runs(limit: int = 100) -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            "SELECT * FROM analysis_runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [{
        "id": row["id"], "filename": row["filename"], "kind": row["kind"],
        "rows": row["row_count"], "flagged": row["flagged_count"],
        "threshold": row["threshold"], "precision": row["precision"],
        "recall": row["recall"], "falsePositiveRate": row["false_positive_rate"],
        "averagePrecision": row["average_precision"], "createdAt": row["created_at"],
        "status": "Evaluated" if row["kind"] == "evaluation" else "Scored",
    } for row in rows]


def update_run(run_id: int, threshold: float, metrics: dict) -> None:
    with connect() as connection:
        connection.execute("""
            UPDATE analysis_runs SET threshold = ?, flagged_count = ?, precision = ?,
                recall = ?, false_positive_rate = ?, average_precision = ?
            WHERE id = ?
        """, (
            threshold, metrics.get("flaggedCount"), metrics.get("precision"),
            metrics.get("recall"), metrics.get("falsePositiveRate"),
            metrics.get("averagePrecision"), run_id,
        ))


def delete_run(run_id: int) -> bool:
    """Delete a report history entry; source CSV files are not persisted."""
    with connect() as connection:
        cursor = connection.execute("DELETE FROM analysis_runs WHERE id = ?", (run_id,))
        return cursor.rowcount > 0

