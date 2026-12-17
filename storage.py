from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from invoiceIQ.extraction import FIELD_LABELS


DATABASE_PATH = Path(__file__).resolve().parents[1] / "data" / "invoiceiq.sqlite3"


def _connect(database_path: Path = DATABASE_PATH) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    return connection


def _initialize(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS invoices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            vendor_name TEXT NOT NULL DEFAULT '',
            invoice_number TEXT NOT NULL DEFAULT '',
            invoice_date TEXT NOT NULL DEFAULT '',
            due_date TEXT NOT NULL DEFAULT '',
            po_number TEXT NOT NULL DEFAULT '',
            product_description TEXT NOT NULL DEFAULT '',
            quantity TEXT NOT NULL DEFAULT '',
            unit_price TEXT NOT NULL DEFAULT '',
            tax TEXT NOT NULL DEFAULT '',
            total_amount TEXT NOT NULL DEFAULT '',
            payment_terms TEXT NOT NULL DEFAULT '',
            saved_at TEXT NOT NULL
        )
        """
    )


def save_invoice(
    filename: str,
    fields: dict[str, str],
    database_path: Path = DATABASE_PATH,
) -> int:
    column_names = ", ".join(FIELD_LABELS)
    placeholders = ", ".join("?" for _ in FIELD_LABELS)
    values = [fields.get(key, "").strip() for key in FIELD_LABELS]

    with _connect(database_path) as connection:
        _initialize(connection)
        cursor = connection.execute(
            f"INSERT INTO invoices (filename, {column_names}, saved_at) "
            f"VALUES (?, {placeholders}, ?)",
            [filename, *values, datetime.now().astimezone().isoformat(timespec="seconds")],
        )
        return int(cursor.lastrowid)


def load_invoice_history(
    limit: int = 50,
    database_path: Path = DATABASE_PATH,
) -> list[dict[str, str | int]]:
    with _connect(database_path) as connection:
        _initialize(connection)
        rows = connection.execute(
            """
            SELECT id, filename, vendor_name, invoice_number, invoice_date, total_amount, saved_at
            FROM invoices
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]
