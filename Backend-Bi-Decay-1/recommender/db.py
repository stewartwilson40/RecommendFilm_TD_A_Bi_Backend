import os
import psycopg2
from psycopg2.extras import RealDictCursor
from psycopg2 import OperationalError, DatabaseError
from dotenv import load_dotenv
from typing import List, Dict, Optional

load_dotenv()
DATABASE_URL = os.environ.get("DATABASE_URL")

def get_db_connection():
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL tidak dikonfigurasi.")

    try:
        conn = psycopg2.connect(
            DATABASE_URL, 
            sslmode='require', 
            cursor_factory=RealDictCursor
        )
        return conn
    except OperationalError as e:
        raise OperationalError(f"Gagal terhubung ke database. Detail: {e}")

def create_history_table():
    query = """
    CREATE TABLE IF NOT EXISTS history (
        id SERIAL PRIMARY KEY,
        user_id TEXT NOT NULL,
        movie_title TEXT NOT NULL,
        movie_id INTEGER NOT NULL,
        genres JSONB NOT NULL DEFAULT '[]'::jsonb,
        timestamp TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
    );
    CREATE INDEX IF NOT EXISTS idx_user_id ON history(user_id);
    CREATE INDEX IF NOT EXISTS idx_timestamp ON history(timestamp);
    CREATE INDEX IF NOT EXISTS idx_genres_gin ON history USING GIN (genres);
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query)
                conn.commit()
    except (OperationalError, DatabaseError) as e:
        print(f"ERROR create_history_table: {e}")

def insert_history(user_id: str, title: str, movie_id: int, genres: Optional[List[str]] = None):
    query = "INSERT INTO history (user_id, movie_title, movie_id, genres) VALUES (%s, %s, %s, %s)"
    params = (user_id, title, movie_id, genres or [])

    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                conn.commit()
    except (OperationalError, DatabaseError) as e:
        print(f"ERROR insert_history: Gagal menyisipkan data. Detail: {e}")

def get_user_history(user_id: str, limit: int = 50) -> List[Dict]:
    query = "SELECT movie_id, movie_title, genres, timestamp FROM history WHERE user_id = %s ORDER BY timestamp DESC LIMIT %s"
    params = (user_id, limit)

    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                return cur.fetchall()
    except (OperationalError, DatabaseError) as e:
        print(f"ERROR get_user_history: Gagal mengambil riwayat. Detail: {e}")
        return []

def get_history_movie_ids(user_id: str, limit: int = 50) -> List[Dict]:
    query = "SELECT movie_id, genres FROM history WHERE user_id = %s ORDER BY timestamp DESC LIMIT %s"
    params = (user_id, limit)

    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                return cur.fetchall()
    except (OperationalError, DatabaseError) as e:
        print(f"ERROR get_history_movie_ids: Gagal mengambil ID dan genre. Detail: {e}")
        return []