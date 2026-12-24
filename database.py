"""
database.py  (Member 5)
All SQLite work for satellite_logs.db lives here.
"""
import sqlite3

DB_NAME = "satellite_logs.db"


def get_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row  # access columns by name
    return conn


def init_db():
    """Create the table if it does not exist yet."""
    conn = get_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS analysis_logs (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            run_time       TEXT NOT NULL,
            before_path    TEXT,
            after_path     TEXT,
            annotated_path TEXT,
            before_date    TEXT,
            after_date     TEXT,
            scale          TEXT,
            roi_x1         INTEGER,
            roi_y1         INTEGER,
            roi_x2         INTEGER,
            roi_y2         INTEGER,
            sensitivity    INTEGER,
            area_pct       REAL,
            added          INTEGER,
            removed        INTEGER,
            net_change     INTEGER
        )
        """
    )
    conn.commit()
    conn.close()


def insert_analysis(record):
    """
    Save one analysis run. record is a dict with the same keys as the columns
    (except id). Returns the new row id.
    """
    columns = [
        "run_time", "before_path", "after_path", "annotated_path",
        "before_date", "after_date", "scale",
        "roi_x1", "roi_y1", "roi_x2", "roi_y2",
        "sensitivity", "area_pct", "added", "removed", "net_change",
    ]
    values = [record.get(c) for c in columns]
    placeholders = ", ".join("?" for _ in columns)

    conn = get_connection()
    cur = conn.execute(
        f"INSERT INTO analysis_logs ({', '.join(columns)}) VALUES ({placeholders})",
        values,
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def fetch_all_analyses():
    """Return all saved runs as a list of dicts, newest first."""
    conn = get_connection()
    rows = conn.execute("SELECT * FROM analysis_logs ORDER BY id DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_analysis(analysis_id):
    """Delete one saved run (handy while testing)."""
    conn = get_connection()
    conn.execute("DELETE FROM analysis_logs WHERE id = ?", (analysis_id,))
    conn.commit()
    conn.close()