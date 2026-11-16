"""
Shared database layer
---------------------
Everything that touches inventory.db lives here so that the detector
(stream_worker.py), the REST API (backend.py) and, indirectly, the dashboard
all agree on one source of truth.

The detector never keeps a count that the UI reads. It only calls
record_detection(); every number you see on screen is read back from here.
"""

import os
import sqlite3
from pathlib import Path

DB_NAME = os.environ.get("FRUIT_DB", str(Path(__file__).with_name("inventory.db")))


def get_connection():
    # A fresh connection per call keeps things simple and thread-safe.
    # timeout lets a writer wait briefly if another connection holds the lock.
    conn = sqlite3.connect(DB_NAME, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS inventory (
            fruit_name TEXT PRIMARY KEY,
            count INTEGER,
            min_threshold INTEGER
        )
    """)

    # One row per fruit the camera has counted (an audit trail of detections)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            fruit_name TEXT NOT NULL,
            track_id INTEGER,
            source TEXT,
            detected_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_detections_session ON detections(session_id)"
    )

    # Pre-populate with starting fruits, but only if the table is empty
    cursor.execute("SELECT COUNT(*) FROM inventory")
    if cursor.fetchone()[0] == 0:
        cursor.executemany(
            "INSERT INTO inventory (fruit_name, count, min_threshold) VALUES (?, ?, ?)",
            [("apple", 50, 15), ("banana", 50, 15), ("orange", 50, 15)],
        )

    conn.commit()
    conn.close()


def record_detection(session_id: str, fruit: str, track_id: int, source: str):
    """
    Called by the detector each time a fruit crosses the line.
    Increments inventory and logs the detection in ONE transaction, so the two
    tables can never disagree.
    """
    conn = get_connection()
    try:
        with conn:  # commits on success, rolls back on error
            cur = conn.execute(
                "UPDATE inventory SET count = count + 1 WHERE fruit_name = ?",
                (fruit,),
            )
            if cur.rowcount == 0:
                raise ValueError(f"Fruit '{fruit}' is not in the inventory table")
            conn.execute(
                "INSERT INTO detections (session_id, fruit_name, track_id, source) "
                "VALUES (?, ?, ?, ?)",
                (session_id, fruit, track_id, source),
            )
    finally:
        conn.close()


def ensure_fruit(fruit: str, min_threshold: int = 15) -> bool:
    """
    Add a fruit to the inventory (count 0) if it is not there yet. Returns True if it was added.
    Called when a fine-tuned model that knows new fruit is used, so detections for it are accepted.
    """
    conn = get_connection()
    try:
        with conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO inventory (fruit_name, count, min_threshold) VALUES (?, 0, ?)",
                (fruit, min_threshold),
            )
            return cur.rowcount > 0
    finally:
        conn.close()


def get_stock():
    """Current stock levels + low-stock alerts (same shape /stock always returned)."""
    conn = get_connection()
    rows = conn.execute("SELECT * FROM inventory").fetchall()
    conn.close()

    stock_list, low_stock_alerts = [], []
    for row in rows:
        stock_list.append({
            "fruit": row["fruit_name"],
            "count": row["count"],
            "min_threshold": row["min_threshold"],
        })
        if row["count"] < row["min_threshold"]:
            low_stock_alerts.append(f"Low stock: {row['fruit_name']} ({row['count']} left)")

    return {"stock": stock_list, "low_stock_alerts": low_stock_alerts}


def get_session_counts(session_id: str | None):
    """How many of each fruit were counted in one detection session."""
    conn = get_connection()
    fruits = [r["fruit_name"] for r in conn.execute("SELECT fruit_name FROM inventory")]
    counts = {f: 0 for f in fruits}
    if session_id:
        for r in conn.execute(
            "SELECT fruit_name, COUNT(*) AS n FROM detections "
            "WHERE session_id = ? GROUP BY fruit_name",
            (session_id,),
        ):
            counts[r["fruit_name"]] = r["n"]
    conn.close()
    return counts
