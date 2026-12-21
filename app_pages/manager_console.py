"""
manager_console.py - Where managers approve or reject support tickets.

WHAT THIS PAGE DOES
-------------------
Every sensitive request the chatbot hands to humans becomes a ticket that
waits here for a manager's decision (see supportbot/tickets.py):

  1. Unlock  : enter your name and the demo passcode (MANAGER_PASSCODE).
               DEMO ONLY - see supportbot/manager_access.py.
  2. Queue   : tickets sorted by deadline, most urgent first.
  3. Review  : the case summary, the masked conversation, and the audit trail.
  4. Decide  : approve or reject with a note the customer will see; later,
               start work and mark it resolved.
"""

from __future__ import annotations

import zlib
from datetime import UTC, datetime

import streamlit as st

from supportbot.manager_access import is_manager_passcode, manager_passcode_configured
from supportbot.tickets import (
    SEVERITY_BADGES,
    STATUS_BADGES,
    STATUS_LABELS,
    TRANSITIONS,
    Ticket,
    TicketError,
    get_ticket_store,
)

st.set_page_config(layout="wide")

# ---------------------------------------------------------------------------
# 1. UNLOCK (demo passcode)
# ---------------------------------------------------------------------------
if not manager_passcode_configured():
    st.title("Manager console")
    st.info(
        "The manager console is locked. Set `MANAGER_PASSCODE` in the `.env` file and restart Streamlit.",
        icon=":material/lock:",
    )
    st.stop()

if not st.session_state.get("manager_name"):
    st.title("Manager console")
    with st.form("manager_unlock", width=420):
        name = st.text_input("Your name", help="Recorded in the audit trail with every decision.")
        passcode = st.text_input("Manager passcode", type="password")
        if st.form_submit_button("Unlock console", icon=":material/login:", type="primary"):
            if not name.strip():
                st.error("Enter your name.")
            elif is_manager_passcode(passcode):
                st.session_state.manager_name = name.strip()
                st.rerun()
            else:
                st.error("That passcode is not correct.")
    st.caption("Demo sign-in: one shared passcode and an unverified name. Production needs real sign-in with a manager role.")
    st.stop()

manager = st.session_state.manager_name
store = get_ticket_store()

# ---------------------------------------------------------------------------
# HEADER AND SUMMARY NUMBERS
# ---------------------------------------------------------------------------
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("Manager console", width="stretch")
    st.caption(f"Signed in as **{manager}** (demo passcode)")
    st.button("Refresh", icon=":material/refresh:")
    if st.button("Lock", icon=":material/logout:"):
        del st.session_state.manager_name
        st.rerun()

try:
    all_tickets = store.list_tickets(limit=500)
except Exception as exc:
    st.error(f"Tickets could not be loaded from the {store.label}: {exc}", icon=":material/error:")
    st.stop()

now = datetime.now(UTC)
pending = [t for t in all_tickets if t.status == "pending_approval"]
with st.container(horizontal=True):
    st.metric("Awaiting approval", len(pending), border=True)
    st.metric("Critical awaiting", sum(t.severity == "critical" for t in pending), border=True)
    st.metric("Past deadline", sum(t.is_overdue(now) for t in pending), border=True)
    st.metric("With specialists", sum(t.status in ("approved", "in_progress") for t in all_tickets), border=True)


def due_text(ticket: Ticket) -> str:
    """How long until (or since) the decision deadline, e.g. "in 45 min" or "overdue by 2 h"."""
    if ticket.status != "pending_approval":
        return "-"
    minutes = int((ticket.sla_due_at - now).total_seconds() // 60)
    amount = f"{abs(minutes)} min" if abs(minutes) < 120 else f"{abs(minutes) // 60} h"
    return f"in {amount}" if minutes >= 0 else f"overdue by {amount}"


# ---------------------------------------------------------------------------
# 2. QUEUE
# ---------------------------------------------------------------------------
status_filter = st.segmented_control(
    "Show",
    options=["pending_approval", "approved", "in_progress", "resolved", "rejected", "all"],
    default="pending_approval",
    format_func=lambda s: "All" if s == "all" else STATUS_LABELS[s],
    required=True,
    key="console_status_filter",
)
tickets = all_tickets if status_filter == "all" else [t for t in all_tickets if t.status == status_filter]

if not tickets:
    st.info("No tickets here.", icon=":material/inbox:")
    st.stop()

selection = st.dataframe(
    [
        {
            "Ticket": t.ticket_id,
            "Severity": t.severity.capitalize(),
            "Category": t.category_label,
            "Customer": t.customer_id,
            "Status": t.status_label,
            "Decision due": due_text(t),
            "Opened (UTC)": t.created_at.strftime("%Y-%m-%d %H:%M"),
        }
        for t in tickets
    ],
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row",
    # The table remembers the selected row by its POSITION. When the list
    # changes (a ticket is approved and leaves this view, or a new one
    # arrives), the same position would point at another ticket, or past
    # the end of the list. A key built from the tickets shown starts a fresh
    # table, with nothing selected, whenever the list changes.
    key=f"console_queue_{status_filter}_{zlib.crc32(' '.join(t.ticket_id for t in tickets).encode())}",
)
selected_rows = selection.selection.rows
if not selected_rows or selected_rows[0] >= len(tickets):
    st.caption("Select a ticket to review it.")
    st.stop()
ticket = tickets[selected_rows[0]]

# ---------------------------------------------------------------------------
# 3. REVIEW
# ---------------------------------------------------------------------------
st.subheader(f"{ticket.ticket_id} · {ticket.category_label}")
with st.container(horizontal=True):
    color, icon = STATUS_BADGES[ticket.status]
    st.badge(ticket.status_label, color=color, icon=icon)
    color, icon = SEVERITY_BADGES[ticket.severity]
    st.badge(f"{ticket.severity.capitalize()} priority", color=color, icon=icon)
    if ticket.is_overdue(now):
        st.badge("Past deadline", color="red", icon=":material/schedule:")

details, history = st.columns([3, 2], gap="large")
with details:
    st.markdown(f"**Summary:** {ticket.summary}")
    st.caption(
        f"Customer {ticket.customer_id} · opened {ticket.created_at:%Y-%m-%d %H:%M} UTC · "
        f"decision due {ticket.sla_due_at:%Y-%m-%d %H:%M} UTC · trace `{ticket.trace_id}`"
    )
    with st.expander("Conversation (personal numbers masked)", icon=":material/forum:", expanded=True):
        for item in ticket.transcript:
            with st.chat_message(item["role"]):
                st.markdown(item["content"])

with history:
    st.markdown("**Audit trail**")
    st.dataframe(
        [
            {
                "When (UTC)": e.created_at.strftime("%m-%d %H:%M"),
                "Action": e.event_type.replace("_", " "),
                "By": e.actor,
                "Note": e.note or "",
            }
            for e in store.events(ticket.ticket_id)
        ],
        hide_index=True,
    )

# ---------------------------------------------------------------------------
# 4. DECIDE
# ---------------------------------------------------------------------------
# The buttons offered depend on the ticket's status (see TRANSITIONS in tickets.py).
ACTION_BUTTONS = {
    "approved": ("Approve", ":material/check_circle:", "primary"),
    "rejected": ("Reject", ":material/cancel:", "secondary"),
    "in_progress": ("Start work", ":material/play_arrow:", "primary"),
    "resolved": ("Mark resolved", ":material/task_alt:", "primary"),
}
next_statuses = [to for (current, to) in TRANSITIONS if current == ticket.status]

if not next_statuses:
    st.caption(f"This ticket is {ticket.status_label.lower()}; no further action is possible.")
else:
    with st.form(f"decide_{ticket.ticket_id}", clear_on_submit=True):
        note = st.text_area(
            "Note to the customer",
            placeholder="Explain the decision or next step. The customer sees this under My tickets.",
        )
        clicked = None
        with st.container(horizontal=True):
            for to_status in next_statuses:
                label, icon, kind = ACTION_BUTTONS[to_status]
                if st.form_submit_button(label, icon=icon, type=kind):
                    clicked = to_status
        if clicked:
            try:
                updated = store.transition(ticket.ticket_id, clicked, manager, note)
            except TicketError as exc:
                st.error(str(exc), icon=":material/error:")
            else:
                st.toast(f"{updated.ticket_id} is now {updated.status_label.lower()}.", icon=":material/check:")
                st.rerun()
