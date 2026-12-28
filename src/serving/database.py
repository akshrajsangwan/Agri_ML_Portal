from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_DIR / "data" / "agri_portal.db"
OTP_TTL_MINUTES = 5
MAX_OTP_ATTEMPTS = 5


def get_db_path() -> Path:
    custom_path = os.getenv("AGRI_DB_PATH")
    return Path(custom_path) if custom_path else DEFAULT_DB_PATH


def get_connection() -> sqlite3.Connection:
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS farmers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                phone TEXT UNIQUE NOT NULL,
                state TEXT NOT NULL,
                district TEXT NOT NULL,
                land_area_ha REAL,
                is_verified INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS otp_codes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                phone TEXT NOT NULL,
                otp_hash TEXT NOT NULL,
                purpose TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                is_used INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                farmer_id INTEGER NOT NULL,
                prediction_type TEXT NOT NULL,
                input_json TEXT NOT NULL,
                output_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (farmer_id) REFERENCES farmers (id) ON DELETE CASCADE
            );
            """
        )


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _hash_otp(phone: str, otp_code: str) -> str:
    return hashlib.sha256(f"{phone}:{otp_code}".encode("utf-8")).hexdigest()


def _row_to_farmer(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    return {
        "id": row["id"],
        "full_name": row["full_name"],
        "phone": row["phone"],
        "state": row["state"],
        "district": row["district"],
        "land_area_ha": row["land_area_ha"],
        "is_verified": bool(row["is_verified"]),
        "created_at": row["created_at"],
    }


def get_farmer_by_phone(phone: str) -> dict | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM farmers WHERE phone = ?", (phone,)).fetchone()
    return _row_to_farmer(row)


def get_farmer_by_id(farmer_id: int) -> dict | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM farmers WHERE id = ?", (farmer_id,)).fetchone()
    return _row_to_farmer(row)


def create_or_update_pending_farmer(
    full_name: str,
    phone: str,
    state: str,
    district: str,
    land_area_ha: float | None = None,
) -> dict:
    now_iso = _utc_now().isoformat()
    with get_connection() as conn:
        existing = conn.execute(
            "SELECT * FROM farmers WHERE phone = ?", (phone,)
        ).fetchone()
        if existing is not None:
            conn.execute(
                """
                UPDATE farmers
                SET full_name = ?, state = ?, district = ?, land_area_ha = ?
                WHERE phone = ?
                """,
                (full_name, state, district, land_area_ha, phone),
            )
        else:
            conn.execute(
                """
                INSERT INTO farmers (full_name, phone, state, district, land_area_ha, is_verified, created_at)
                VALUES (?, ?, ?, ?, ?, 0, ?)
                """,
                (full_name, phone, state, district, land_area_ha, now_iso),
            )
        row = conn.execute("SELECT * FROM farmers WHERE phone = ?", (phone,)).fetchone()
    return _row_to_farmer(row)


def create_otp(phone: str, purpose: str, ttl_minutes: int = OTP_TTL_MINUTES) -> str:
    otp_code = f"{secrets.randbelow(1_000_000):06d}"
    now = _utc_now()
    expires_at = (now + timedelta(minutes=ttl_minutes)).isoformat()
    otp_hash = _hash_otp(phone, otp_code)

    with get_connection() as conn:
        # Invalidate any older unused OTPs for this phone number
        conn.execute(
            "UPDATE otp_codes SET is_used = 1 WHERE phone = ? AND is_used = 0",
            (phone,),
        )
        conn.execute(
            """
            INSERT INTO otp_codes (phone, otp_hash, purpose, expires_at, attempts, is_used, created_at)
            VALUES (?, ?, ?, ?, 0, 0, ?)
            """,
            (phone, otp_hash, purpose, expires_at, now.isoformat()),
        )
    return otp_code


def verify_otp(phone: str, otp_code: str) -> tuple[bool, str, dict | None]:
    with get_connection() as conn:
        otp_row = conn.execute(
            """
            SELECT * FROM otp_codes
            WHERE phone = ? AND is_used = 0
            ORDER BY id DESC
            LIMIT 1
            """,
            (phone,),
        ).fetchone()

        if otp_row is None:
            return False, "No active OTP found for this phone number. Please request a new OTP.", None

        if otp_row["attempts"] >= MAX_OTP_ATTEMPTS:
            conn.execute("UPDATE otp_codes SET is_used = 1 WHERE id = ?", (otp_row["id"],))
            return False, "Too many failed OTP attempts. Please request a new OTP.", None

        expires_at = datetime.fromisoformat(otp_row["expires_at"])
        if _utc_now() > expires_at:
            conn.execute("UPDATE otp_codes SET is_used = 1 WHERE id = ?", (otp_row["id"],))
            return False, "OTP has expired. Please request a new OTP.", None

        expected_hash = otp_row["otp_hash"]
        provided_hash = _hash_otp(phone, otp_code)
        if not hmac.compare_digest(expected_hash, provided_hash):
            conn.execute(
                "UPDATE otp_codes SET attempts = attempts + 1 WHERE id = ?",
                (otp_row["id"],),
            )
            return False, "Invalid OTP. Please check the 6-digit code and try again.", None

        conn.execute("UPDATE otp_codes SET is_used = 1 WHERE id = ?", (otp_row["id"],))
        conn.execute("UPDATE farmers SET is_verified = 1 WHERE phone = ?", (phone,))
        farmer_row = conn.execute("SELECT * FROM farmers WHERE phone = ?", (phone,)).fetchone()

    return True, "OTP verified successfully.", _row_to_farmer(farmer_row)


def save_prediction(
    farmer_id: int,
    prediction_type: str,
    input_data: dict,
    output_data: dict,
) -> int:
    now_iso = _utc_now().isoformat()
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO prediction_history (farmer_id, prediction_type, input_json, output_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                farmer_id,
                prediction_type,
                json.dumps(input_data),
                json.dumps(output_data),
                now_iso,
            ),
        )
        return int(cursor.lastrowid)


def get_farmer_history(farmer_id: int, limit: int = 50) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, farmer_id, prediction_type, input_json, output_json, created_at
            FROM prediction_history
            WHERE farmer_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (farmer_id, limit),
        ).fetchall()

    return [
        {
            "id": row["id"],
            "farmer_id": row["farmer_id"],
            "prediction_type": row["prediction_type"],
            "input_data": json.loads(row["input_json"]),
            "output_data": json.loads(row["output_json"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]
