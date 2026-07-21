"""
db.py
-----
Two independent responsibilities, both backed by a single SQLite file:

1. Chat history logging
   Every {user_input, final_response} pair from the graph is written to a
   `chat_history` table. This is separate from LangGraph's own checkpointer
   (which persists full graph *state* for resuming a thread) - this table is
   a simple, human-readable transcript per thread_id.

2. Document dedup tracking
   `processed_documents` records the MD5 hash of every PDF that has already
   been loaded -> split -> embedded into Chroma. Before ingesting a file,
   backend.py checks this table and skips re-embedding if the same content
   was already processed - even if it's uploaded again under a different path.
"""
import sqlite3
import hashlib
from datetime import datetime
from contextlib import contextmanager

DB_PATH = "app_data.db"


@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    """Creates both tables if they don't exist yet. Call once at app startup."""
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id TEXT NOT NULL,
                user_message TEXT NOT NULL,
                ai_message TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS processed_documents (
                file_hash TEXT PRIMARY KEY,
                file_path TEXT NOT NULL,
                processed_at TEXT NOT NULL
            )
        """)
        conn.commit()


# ---------------------------- Chat history ----------------------------

def save_message(thread_id: str, user_message: str, ai_message: str):
    """
    Persists one conversational turn.

    Note: this stores message *content* as plain text, not pickled
    HumanMessage/AIMessage objects. SQLite has no native way to store those
    objects, and pickling LangChain message classes is fragile across
    LangChain/langgraph version bumps (pickle breaks silently on schema
    changes). Plain text is version-proof and still gives you exactly the
    {'user': ..., 'AI': ...} shape when read back via get_chat_history().
    """
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO chat_history (thread_id, user_message, ai_message, created_at) VALUES (?, ?, ?, ?)",
            (thread_id, user_message, ai_message, datetime.utcnow().isoformat())
        )
        conn.commit()


def get_chat_history(thread_id: str) -> list[dict]:
    """Returns all turns for a thread_id, oldest first, as [{'user':..., 'AI':..., 'created_at':...}, ...]"""
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT user_message, ai_message, created_at FROM chat_history WHERE thread_id = ? ORDER BY id ASC",
            (thread_id,)
        )
        rows = cur.fetchall()
    return [{"user": r[0], "AI": r[1], "created_at": r[2]} for r in rows]


# ---------------------------- Document dedup ----------------------------

def _hash_file(path: str) -> str:
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def is_document_processed(path: str) -> bool:
    file_hash = _hash_file(path)
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT 1 FROM processed_documents WHERE file_hash = ?", (file_hash,))
        return cur.fetchone() is not None


def mark_document_processed(path: str):
    file_hash = _hash_file(path)
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT OR IGNORE INTO processed_documents (file_hash, file_path, processed_at) VALUES (?, ?, ?)",
            (file_hash, path, datetime.utcnow().isoformat())
        )
        conn.commit()
