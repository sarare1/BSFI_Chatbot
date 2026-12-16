"""
tickets.py - Support tickets and the manager approval workflow.

WHAT THIS FILE DOES
-------------------
When the chatbot hands a sensitive issue to humans, it opens a TICKET.
A manager must approve (or reject) every ticket before specialists act on
it. Each ticket moves through these statuses:

    pending_approval --approve--> approved --start--> in_progress --resolve--> resolved
            |
            +--------reject-----> rejected

Only the moves drawn above are allowed; anything else (for example,
resolving a ticket nobody approved) is refused. Every move is written to an
AUDIT TRAIL (the ticket_events table) with who made it, when, and why, in
the same all-or-nothing step as the status change itself.

WHERE TICKETS ARE STORED
------------------------
  - Supabase PostgreSQL, when DATABASE_URL is set (tables in db/schema.sql).
  - Otherwise a local SQLite file (data/tickets.db, or TICKETS_DB_PATH), so
    the workflow also works offline and in the tests.
Unlike customer data, there is NO silent switch between the two: if the
database is configured but down, creating a ticket fails loudly, so tickets
never end up somewhere the managers are not looking.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

from opentelemetry import trace

from supportbot import db
from supportbot.observability import record_ticket, record_ticket_decision
from supportbot.safety import SEVERITY_SLA_HOURS, get_category

_tracer = trace.get_tracer("northstar.supportbot")

DEFAULT_SQLITE_PATH = Path(__file__).resolve().parent.parent / "data" / "tickets.db"

# Friendly names for each status, shown on the web pages.
STATUS_LABELS = {
    "pending_approval": "Awaiting manager approval",
    "approved": "Approved",
    "rejected": "Rejected",
    "in_progress": "Specialist working on it",
    "resolved": "Resolved",
}
# Badge colour and icon for each status on the web pages.
STATUS_BADGES = {
    "pending_approval": ("orange", ":material/pending_actions:"),
    "approved": ("blue", ":material/verified_user:"),
    "rejected": ("gray", ":material/block:"),
    "in_progress": ("violet", ":material/support_agent:"),
    "resolved": ("green", ":material/task_alt:"),
}
SEVERITY_BADGES = {
    "critical": ("red", ":material/priority_high:"),
    "high": ("orange", ":material/warning:"),
    "normal": ("gray", ":material/info:"),
}
# Tickets that are still "live" (a repeat message is added to them instead
# of opening a duplicate ticket).
OPEN_STATUSES = ("pending_approval", "approved", "in_progress")

# The allowed moves: (from status, to status) -> the name of the action.
TRANSITIONS = {
    ("pending_approval", "approved"): "approve",
    ("pending_approval", "rejected"): "reject",
    ("approved", "in_progress"): "start",
    ("in_progress", "resolved"): "resolve",
}


class TicketError(Exception):
    """A ticket action that is not allowed (the message says why, in plain words)."""


@dataclass(frozen=True)
class Ticket:
    """
    One support ticket.
        transcript    - the conversation, as [{"role": "user"|"assistant", "content": ...}],
                        with personal numbers already masked
        sla_due_at    - the manager's deadline for a decision
        decided_by    - the manager who approved or rejected it
        decision_note - the latest note to the customer (shown in "My tickets")
    """

    ticket_id: str
    customer_id: str
    category: str
    severity: str
    status: str
    summary: str
    transcript: list[dict[str, str]]
    trace_id: str
    created_at: datetime
    updated_at: datetime
    sla_due_at: datetime
    decided_by: str | None
    decided_at: datetime | None
    decision_note: str | None

    @property
    def category_label(self) -> str:
        return get_category(self.category).label

    @property
    def status_label(self) -> str:
        return STATUS_LABELS[self.status]

    def is_overdue(self, now: datetime | None = None) -> bool:
        """True if the ticket still awaits a decision after its deadline."""
        return self.status == "pending_approval" and (now or _now()) > self.sla_due_at


@dataclass(frozen=True)
class TicketEvent:
    """One line of a ticket's audit trail."""

    event_id: int
    ticket_id: str
    event_type: str  # "created", "customer_message", "approve", "reject", "start", "resolve"
    from_status: str | None
    to_status: str | None
    actor: str  # "chatbot" or the manager's name
    note: str | None
    created_at: datetime


def _now() -> datetime:
    return datetime.now(UTC)


def _as_datetime(value: Any) -> datetime:
    # PostgreSQL returns datetime objects; SQLite returns ISO text.
    return value if isinstance(value, datetime) else datetime.fromisoformat(value)


def _ticket_from_row(row: dict[str, Any]) -> Ticket:
    transcript = row["transcript"]
    if isinstance(transcript, str):
        transcript = json.loads(transcript)
    return Ticket(
        ticket_id=row["ticket_id"],
        customer_id=row["customer_id"],
        category=row["category"],
        severity=row["severity"],
        status=row["status"],
        summary=row["summary"],
        transcript=transcript,
        trace_id=row["trace_id"],
        created_at=_as_datetime(row["created_at"]),
        updated_at=_as_datetime(row["updated_at"]),
        sla_due_at=_as_datetime(row["sla_due_at"]),
        decided_by=row["decided_by"],
        decided_at=_as_datetime(row["decided_at"]) if row["decided_at"] else None,
        decision_note=row["decision_note"],
    )


# Table design for the local SQLite file (same columns as db/schema.sql).
_SQLITE_SCHEMA = """
create table if not exists tickets (
    ticket_id text primary key, customer_id text not null, category text not null,
    severity text not null, status text not null, summary text not null, transcript text not null,
    trace_id text not null, created_at text not null, updated_at text not null, sla_due_at text not null,
    decided_by text, decided_at text, decision_note text
);
create table if not exists ticket_events (
    event_id integer primary key autoincrement, ticket_id text not null references tickets (ticket_id),
    event_type text not null, from_status text, to_status text, actor text not null, note text,
    created_at text not null
);
create trigger if not exists ticket_events_no_update before update on ticket_events
    begin select raise(abort, 'ticket_events is append-only'); end;
create trigger if not exists ticket_events_no_delete before delete on ticket_events
    begin select raise(abort, 'ticket_events is append-only'); end;
"""

_TICKET_COLUMNS = (
    "ticket_id, customer_id, category, severity, status, summary, transcript, trace_id, "
    "created_at, updated_at, sla_due_at, decided_by, decided_at, decision_note"
)

# A function that runs one SQL statement inside a transaction and returns
# (rows, number of rows changed).
_Execute = Callable[[str, tuple[Any, ...]], tuple[list[dict[str, Any]], int]]


class TicketStore:
    """
    Saves and loads tickets. The same SQL runs on both backends; the small
    differences (SQLite writes "?" where PostgreSQL writes "%s", and stores
    dates as text) are handled in _read() and _transaction().
    """

    def __init__(self, sqlite_path: Path | str | None = None):
        """
        INPUT: sqlite_path - None to use Supabase PostgreSQL, or a file path
               (or ":memory:") to use a local SQLite database.
        """
        self.is_postgres = sqlite_path is None
        self._lock = threading.Lock()
        if sqlite_path is not None:
            if sqlite_path != ":memory:":
                Path(sqlite_path).parent.mkdir(parents=True, exist_ok=True)
            # check_same_thread=False: Streamlit serves each browser tab from its
            # own thread, so the connection is shared (self._lock keeps it safe).
            self._sqlite = sqlite3.connect(str(sqlite_path), check_same_thread=False)
            self._sqlite.row_factory = sqlite3.Row
            self._sqlite.executescript(_SQLITE_SCHEMA)

    @property
    def label(self) -> str:
        """Where tickets are stored, for display on the web pages."""
        return "Supabase database" if self.is_postgres else "local SQLite file"

    # ---------------- low-level helpers ----------------
    @staticmethod
    def _sqlite_params(params: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple(p.isoformat() if isinstance(p, datetime) else p for p in params)

    def _read(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        if self.is_postgres:
            return db._query(sql, params)
        with self._lock:
            cursor = self._sqlite.execute(sql.replace("%s", "?"), self._sqlite_params(params))
            return [dict(row) for row in cursor.fetchall()]

    @contextmanager
    def _transaction(self) -> Iterator[_Execute]:
        """Yield an execute() function whose statements all succeed or are all undone."""
        if self.is_postgres:
            with db.transaction() as conn:

                def execute(sql: str, params: tuple[Any, ...] = ()) -> tuple[list[dict[str, Any]], int]:
                    cursor = conn.execute(sql, params)
                    return (cursor.fetchall() if cursor.description else []), cursor.rowcount

                yield execute
        else:
            with self._lock, self._sqlite:  # "with connection" = commit at the end, or undo on error

                def execute(sql: str, params: tuple[Any, ...] = ()) -> tuple[list[dict[str, Any]], int]:
                    cursor = self._sqlite.execute(sql.replace("%s", "?"), self._sqlite_params(params))
                    return [dict(row) for row in cursor.fetchall()], cursor.rowcount

                yield execute

    @staticmethod
    def _add_event(execute: _Execute, ticket_id: str, event_type: str, from_status: str | None,
                   to_status: str | None, actor: str, note: str | None, at: datetime) -> None:
        execute(
            "insert into ticket_events (ticket_id, event_type, from_status, to_status, actor, note, created_at) "
            "values (%s, %s, %s, %s, %s, %s, %s)",
            (ticket_id, event_type, from_status, to_status, actor, note, at),
        )

    # ---------------- creating tickets ----------------
    def open_ticket(
        self,
        customer_id: str,
        category: str,
        summary: str,
        transcript: list[dict[str, str]],
        trace_id: str,
    ) -> tuple[Ticket, bool]:
        """
        Open a ticket for a sensitive request, or add to the customer's open one.

        INPUT:
            customer_id - e.g. "CUST-1001"
            category    - a key from safety.py, e.g. "fraud"
            summary     - short case summary for the manager (already masked)
            transcript  - the conversation so far (already masked)
            trace_id    - the request's trace ID, to find it in Grafana
        OUTPUT:
            (the ticket, True if it is new / False if an open ticket for the
            same customer and category was updated instead)

        Repeating "my card was stolen" three times therefore gives the manager
        one ticket with three messages, not three tickets.
        """
        with _tracer.start_as_current_span("ticket.open") as span:
            now = _now()
            severity = get_category(category).severity
            with self._transaction() as execute:
                existing, _ = execute(
                    f"select ticket_id, status from tickets where customer_id = %s and category = %s "
                    f"and status in ({', '.join(['%s'] * len(OPEN_STATUSES))}) order by created_at desc limit 1",
                    (customer_id, category, *OPEN_STATUSES),
                )
                if existing:
                    ticket_id = existing[0]["ticket_id"]
                    execute(
                        "update tickets set transcript = %s, updated_at = %s where ticket_id = %s",
                        (json.dumps(transcript), now, ticket_id),
                    )
                    self._add_event(execute, ticket_id, "customer_message", None, None, "chatbot",
                                    transcript[-1]["content"] if transcript else None, now)
                    created = False
                else:
                    ticket_id = f"NS-{secrets.token_hex(4).upper()}"
                    execute(
                        f"insert into tickets ({_TICKET_COLUMNS}) "
                        "values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                        (ticket_id, customer_id, category, severity, "pending_approval", summary,
                         json.dumps(transcript), trace_id, now, now,
                         now + timedelta(hours=SEVERITY_SLA_HOURS[severity]), None, None, None),
                    )
                    self._add_event(execute, ticket_id, "created", None, "pending_approval", "chatbot", summary, now)
                    created = True
            span.set_attribute("supportbot.ticket_category", category)
            span.set_attribute("supportbot.ticket_severity", severity)
            span.set_attribute("supportbot.ticket_created", created)
            if created:
                record_ticket(category, severity)
            return self._get_existing(ticket_id), created

    # ---------------- reading tickets ----------------
    def get(self, ticket_id: str) -> Ticket | None:
        """INPUT: a ticket ID.  OUTPUT: the ticket, or None if there is no such ticket."""
        rows = self._read(f"select {_TICKET_COLUMNS} from tickets where ticket_id = %s", (ticket_id,))
        return _ticket_from_row(rows[0]) if rows else None

    def _get_existing(self, ticket_id: str) -> Ticket:
        ticket = self.get(ticket_id)
        if ticket is None:
            raise TicketError(f"Ticket {ticket_id} does not exist.")
        return ticket

    def list_tickets(self, statuses: tuple[str, ...] | None = None, customer_id: str | None = None,
                     limit: int = 200) -> list[Ticket]:
        """
        INPUT:
            statuses    - only these statuses (None = all)
            customer_id - only this customer's tickets (None = everyone's)
        OUTPUT:
            tickets, most urgent deadline first for the manager's queue,
            or newest first when listing one customer's tickets
        """
        conditions: list[str] = []
        params: list[Any] = []
        if statuses:
            conditions.append(f"status in ({', '.join(['%s'] * len(statuses))})")
            params.extend(statuses)
        if customer_id:
            conditions.append("customer_id = %s")
            params.append(customer_id)
        where = f"where {' and '.join(conditions)}" if conditions else ""
        order = "created_at desc" if customer_id else "sla_due_at asc"
        rows = self._read(f"select {_TICKET_COLUMNS} from tickets {where} order by {order} limit %s", (*params, limit))
        return [_ticket_from_row(row) for row in rows]

    def events(self, ticket_id: str) -> list[TicketEvent]:
        """INPUT: a ticket ID.  OUTPUT: its audit trail, oldest first."""
        rows = self._read(
            "select event_id, ticket_id, event_type, from_status, to_status, actor, note, created_at "
            "from ticket_events where ticket_id = %s order by event_id",
            (ticket_id,),
        )
        return [TicketEvent(**{**row, "created_at": _as_datetime(row["created_at"])}) for row in rows]

    # ---------------- the approval workflow ----------------
    def transition(self, ticket_id: str, to_status: str, actor: str, note: str) -> Ticket:
        """
        Move a ticket to a new status (approve, reject, start, or resolve).

        INPUT:
            ticket_id - e.g. "NS-3F9A1C2B"
            to_status - "approved", "rejected", "in_progress", or "resolved"
            actor     - the manager's name, recorded in the audit trail
            note      - why; required, and shown to the customer
        OUTPUT:
            the updated ticket
        Raises TicketError if the move is not allowed, the note or name is
        missing, or someone else changed the ticket first.
        """
        actor, note = actor.strip(), note.strip()
        if not actor:
            raise TicketError("Enter your name so the decision can be recorded.")
        if not note:
            raise TicketError("Add a note explaining the decision; the customer will see it.")
        ticket = self.get(ticket_id)
        if ticket is None:
            raise TicketError(f"Ticket {ticket_id} does not exist.")
        action = TRANSITIONS.get((ticket.status, to_status))
        if action is None:
            raise TicketError(
                f"A ticket that is '{ticket.status_label}' cannot be moved to '{STATUS_LABELS.get(to_status, to_status)}'."
            )

        with _tracer.start_as_current_span("ticket.transition") as span:
            span.set_attribute("supportbot.ticket_action", action)
            now = _now()
            decision = action in ("approve", "reject")
            with self._transaction() as execute:
                # "and status = %s" makes this safe when two managers click at
                # the same moment: only the first update finds the old status.
                _, changed = execute(
                    "update tickets set status = %s, updated_at = %s, decision_note = %s"
                    + (", decided_by = %s, decided_at = %s" if decision else "")
                    + " where ticket_id = %s and status = %s",
                    (to_status, now, note, *((actor, now) if decision else ()), ticket_id, ticket.status),
                )
                if changed != 1:
                    raise TicketError("Someone else updated this ticket just now. Reload it and try again.")
                self._add_event(execute, ticket_id, action, ticket.status, to_status, actor, note, now)
            if decision:
                record_ticket_decision(to_status, ticket.severity, (now - ticket.created_at).total_seconds())
            return self._get_existing(ticket_id)


@lru_cache(maxsize=4)
def _store_for(sqlite_path: str | None) -> TicketStore:
    return TicketStore(sqlite_path)


def get_ticket_store() -> TicketStore:
    """
    OUTPUT: the shared ticket store: Supabase when DATABASE_URL is set,
            otherwise the local SQLite file (TICKETS_DB_PATH or data/tickets.db).
    """
    if db.database_url():
        return _store_for(None)
    return _store_for(os.getenv("TICKETS_DB_PATH") or str(DEFAULT_SQLITE_PATH))
