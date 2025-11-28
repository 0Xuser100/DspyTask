from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class SQLResult:
    columns: List[str]
    rows: List[tuple]
    error: Optional[str] = None


class SQLiteTool:
    """Lightweight wrapper around sqlite3 with table introspection."""

    def __init__(self, db_path: Path):
        self.db_path = db_path

    def run(self, sql: str, params: Optional[tuple] = None) -> SQLResult:
        params = params or ()
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute(sql, params)
            rows = cur.fetchall()
            columns = [description[0] for description in cur.description] if cur.description else []
            conn.close()
            return SQLResult(columns=columns, rows=rows, error=None)
        except Exception as exc:  # pragma: no cover - defensive logging
            return SQLResult(columns=[], rows=[], error=str(exc))

    def list_tables(self) -> List[str]:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' OR type='view';")
        rows = [r[0] for r in cur.fetchall()]
        conn.close()
        return rows


TABLE_NAME_MAP: Dict[str, str] = {
    "orders": "Orders",
    "order details": "Order Details",
    "order_details": "Order Details",
    "order_items": "Order Details",
    "products": "Products",
    "customers": "Customers",
    "categories": "Categories",
    "suppliers": "Suppliers",
}


def extract_tables_from_sql(sql: str) -> List[str]:
    """Best-effort extraction of table names for citation purposes."""
    tokens = re.findall(r"from\s+([\w\s\"[\]]+)|join\s+([\w\s\"[\]]+)", sql, flags=re.IGNORECASE)
    seen = set()
    for from_part, join_part in tokens:
        candidate = (from_part or join_part).strip()
        for token in candidate.split():
            base_name = token.strip("\"[]").lower()
            if base_name in TABLE_NAME_MAP:
                seen.add(TABLE_NAME_MAP[base_name])
    return sorted(seen)
