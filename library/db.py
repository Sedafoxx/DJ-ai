import sqlite3
import os
from typing import Optional
from config import DB_PATH


def get_conn() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS tracks (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            path        TEXT UNIQUE NOT NULL,
            filename    TEXT NOT NULL,
            artist      TEXT DEFAULT '',
            title       TEXT DEFAULT '',
            album       TEXT DEFAULT '',
            bpm         REAL DEFAULT 0,
            key         TEXT DEFAULT '',
            energy      REAL DEFAULT 0,
            loudness    REAL DEFAULT 0,
            duration    REAL DEFAULT 0,
            spotify_id  TEXT DEFAULT '',
            play_count  INTEGER DEFAULT 0,
            last_played TEXT DEFAULT NULL,
            created_at  TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS transitions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            track_a_id  INTEGER NOT NULL,
            track_b_id  INTEGER NOT NULL,
            score       REAL DEFAULT 0.5,
            play_count  INTEGER DEFAULT 0,
            created_at  TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (track_a_id) REFERENCES tracks(id),
            FOREIGN KEY (track_b_id) REFERENCES tracks(id)
        );

        CREATE TABLE IF NOT EXISTS requests (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            query       TEXT NOT NULL,
            track_id    INTEGER DEFAULT NULL,
            status      TEXT DEFAULT 'pending',
            created_at  TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (track_id) REFERENCES tracks(id)
        );

        CREATE INDEX IF NOT EXISTS idx_tracks_bpm ON tracks(bpm);
        CREATE INDEX IF NOT EXISTS idx_tracks_key ON tracks(key);
        CREATE INDEX IF NOT EXISTS idx_requests_status ON requests(status);
    """)
    conn.commit()
    conn.close()


def track_exists(path: str) -> bool:
    conn = get_conn()
    row = conn.execute("SELECT id FROM tracks WHERE path = ?", (path,)).fetchone()
    conn.close()
    return row is not None


def upsert_track(path: str, filename: str, artist: str, title: str,
                 bpm: float, key: str, duration: float,
                 energy: float = 0, loudness: float = 0, album: str = ''):
    conn = get_conn()
    conn.execute("""
        INSERT INTO tracks (path, filename, artist, title, album, bpm, key, energy, loudness, duration)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(path) DO UPDATE SET
            bpm=excluded.bpm, key=excluded.key, energy=excluded.energy,
            loudness=excluded.loudness, artist=excluded.artist, title=excluded.title
    """, (path, filename, artist, title, album, bpm, key, energy, loudness, duration))
    conn.commit()
    conn.close()


def get_track(track_id: int) -> Optional[dict]:
    conn = get_conn()
    row = conn.execute("SELECT * FROM tracks WHERE id = ?", (track_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_tracks() -> list[dict]:
    conn = get_conn()
    rows = conn.execute("SELECT * FROM tracks ORDER BY artist, title").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def search_tracks(query: str) -> list[dict]:
    conn = get_conn()
    q = f"%{query}%"
    rows = conn.execute(
        "SELECT * FROM tracks WHERE artist LIKE ? OR title LIKE ? ORDER BY artist, title LIMIT 50",
        (q, q)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_candidates(current_bpm: float, current_key: str, tolerance: float, exclude_id: int) -> list[dict]:
    conn = get_conn()
    rows = conn.execute("""
        SELECT * FROM tracks
        WHERE bpm BETWEEN ? AND ?
          AND id != ?
        ORDER BY RANDOM()
        LIMIT 20
    """, (current_bpm - tolerance, current_bpm + tolerance, exclude_id)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def record_play(track_id: int):
    conn = get_conn()
    conn.execute("""
        UPDATE tracks SET play_count = play_count + 1,
            last_played = datetime('now')
        WHERE id = ?
    """, (track_id,))
    conn.commit()
    conn.close()


def upsert_transition(track_a_id: int, track_b_id: int, score: float):
    conn = get_conn()
    existing = conn.execute(
        "SELECT id, score, play_count FROM transitions WHERE track_a_id=? AND track_b_id=?",
        (track_a_id, track_b_id)
    ).fetchone()
    if existing:
        new_score = (existing['score'] * existing['play_count'] + score) / (existing['play_count'] + 1)
        conn.execute(
            "UPDATE transitions SET score=?, play_count=play_count+1 WHERE id=?",
            (new_score, existing['id'])
        )
    else:
        conn.execute(
            "INSERT INTO transitions (track_a_id, track_b_id, score, play_count) VALUES (?,?,?,1)",
            (track_a_id, track_b_id, score)
        )
    conn.commit()
    conn.close()


def get_transition_score(track_a_id: int, track_b_id: int) -> float:
    conn = get_conn()
    row = conn.execute(
        "SELECT score FROM transitions WHERE track_a_id=? AND track_b_id=?",
        (track_a_id, track_b_id)
    ).fetchone()
    conn.close()
    return row['score'] if row else 0.5


def add_request(query: str) -> int:
    conn = get_conn()
    cur = conn.execute("INSERT INTO requests (query) VALUES (?)", (query,))
    req_id = cur.lastrowid
    conn.commit()
    conn.close()
    return req_id


def get_pending_requests() -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT r.*, t.artist, t.title FROM requests r LEFT JOIN tracks t ON r.track_id=t.id WHERE r.status='pending' ORDER BY r.created_at"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_request(req_id: int, status: str, track_id: Optional[int] = None):
    conn = get_conn()
    if track_id is not None:
        conn.execute("UPDATE requests SET status=?, track_id=? WHERE id=?", (status, track_id, req_id))
    else:
        conn.execute("UPDATE requests SET status=? WHERE id=?", (status, req_id))
    conn.commit()
    conn.close()
