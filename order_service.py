"""Order lookup and SQLite-backed ticket, analytics, and CSAT feedback store."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import DB_PATH, SAMPLE_ORDERS_PATH


class SupportDataService:
    """Handles mock CRM orders and persistent SQLite tickets/interactions."""

    def __init__(self, db_path: Path = DB_PATH, orders_path: Path = SAMPLE_ORDERS_PATH) -> None:
        self.db_path = db_path
        self.orders_path = orders_path
        self.orders = self._load_orders()
        self._init_db()

    def _load_orders(self) -> dict[str, dict[str, Any]]:
        if not self.orders_path.exists():
            return {}
        with self.orders_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    customer_name TEXT,
                    customer_tier TEXT,
                    user_message TEXT NOT NULL,
                    bot_response TEXT NOT NULL,
                    intent TEXT,
                    confidence REAL,
                    sentiment_label TEXT,
                    sentiment_score REAL,
                    urgency TEXT,
                    auto_resolved INTEGER NOT NULL,
                    escalated INTEGER NOT NULL,
                    response_ms REAL,
                    provider TEXT,
                    csat_rating INTEGER
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    customer_name TEXT,
                    customer_tier TEXT,
                    order_id TEXT,
                    intent TEXT,
                    priority TEXT NOT NULL,
                    status TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    summary TEXT NOT NULL
                )
                """
            )

    def lookup_order(self, order_id: str) -> dict[str, Any] | None:
        return self.orders.get(order_id.strip().upper())

    def list_orders(self) -> list[dict[str, Any]]:
        return list(self.orders.values())

    def log_interaction(
        self,
        *,
        session_id: str,
        customer_name: str,
        customer_tier: str,
        user_message: str,
        bot_response: str,
        intent: str,
        confidence: float,
        sentiment_label: str,
        sentiment_score: float,
        urgency: str,
        escalated: bool,
        response_ms: float,
        provider: str,
    ) -> int:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO interactions (
                    timestamp, session_id, customer_name, customer_tier,
                    user_message, bot_response, intent, confidence,
                    sentiment_label, sentiment_score, urgency,
                    auto_resolved, escalated, response_ms, provider
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    session_id,
                    customer_name,
                    customer_tier,
                    user_message,
                    bot_response,
                    intent,
                    confidence,
                    sentiment_label,
                    sentiment_score,
                    urgency,
                    0 if escalated else 1,
                    1 if escalated else 0,
                    round(response_ms, 2),
                    provider,
                ),
            )
            return int(cur.lastrowid)

    def save_csat(self, interaction_id: int, rating: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE interactions SET csat_rating = ? WHERE id = ?",
                (rating, interaction_id),
            )

    def create_ticket(
        self,
        *,
        customer_name: str,
        customer_tier: str,
        order_id: str | None,
        intent: str,
        priority: str,
        subject: str,
        summary: str,
    ) -> str:
        ticket_id = f"TKT-{uuid.uuid4().hex[:6].upper()}"
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tickets (
                    ticket_id, created_at, customer_name, customer_tier,
                    order_id, intent, priority, status, subject, summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id,
                    ts,
                    customer_name,
                    customer_tier,
                    order_id or "",
                    intent,
                    priority,
                    "Open",
                    subject,
                    summary,
                ),
            )
        return ticket_id

    def list_tickets(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM tickets ORDER BY created_at DESC").fetchall()
            return [dict(row) for row in rows]

    def update_ticket_status(self, ticket_id: str, new_status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE tickets SET status = ? WHERE ticket_id = ?",
                (new_status, ticket_id),
            )

    def list_interactions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM interactions ORDER BY id DESC").fetchall()
            return [dict(row) for row in rows]

    def get_summary_metrics(self) -> dict[str, Any]:
        """Aggregate metrics illustrating automation, speed, 24/7 availability, and CX."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM interactions").fetchall()
            ticket_count = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]

        total = len(rows)
        if total == 0:
            return {
                "total_queries": 0,
                "auto_resolution_rate": 0.0,
                "escalation_rate": 0.0,
                "avg_response_ms": 0.0,
                "avg_sentiment": 0.0,
                "avg_csat": 0.0,
                "rated_count": 0,
                "ticket_count": int(ticket_count),
                "estimated_minutes_saved": 0.0,
            }

        auto_resolved = sum(int(r["auto_resolved"]) for r in rows)
        escalated = sum(int(r["escalated"]) for r in rows)
        avg_ms = sum(float(r["response_ms"] or 0) for r in rows) / total
        avg_sent = sum(float(r["sentiment_score"] or 0) for r in rows) / total
        ratings = [int(r["csat_rating"]) for r in rows if r["csat_rating"] is not None]
        avg_csat = (sum(ratings) / len(ratings)) if ratings else 0.0

        # Industry conservative estimate: ~4.5 minutes of manual agent time per resolved ticket
        minutes_saved = auto_resolved * 4.5

        return {
            "total_queries": total,
            "auto_resolution_rate": round((auto_resolved / total) * 100, 1),
            "escalation_rate": round((escalated / total) * 100, 1),
            "avg_response_ms": round(avg_ms, 1),
            "avg_sentiment": round(avg_sent, 2),
            "avg_csat": round(avg_csat, 2),
            "rated_count": len(ratings),
            "ticket_count": int(ticket_count),
            "estimated_minutes_saved": round(minutes_saved, 1),
        }
