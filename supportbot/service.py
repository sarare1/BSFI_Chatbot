"""
service.py - The single "front door" for handling one customer message.

WHAT THIS FILE DOES
-------------------
The web page (app_pages/customer_chat.py) and the tests both call
run_support_request() rather than talking to the flowchart directly.
This function:
  1. Prepares a blank "notepad" (state) with the customer's message.
  2. Runs it through the chatbot flowchart built in graph.py.
  3. Records a trace (a log entry for monitoring; see observability.py).
  4. If the request was escalated, opens a support ticket that waits for a
     manager's approval (see tickets.py), and tells the customer its number.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from supportbot.observability import get_tracer, record_request
from supportbot.safety import SEVERITY_SLA_HOURS, get_category, mask_pii
from supportbot.tickets import TicketStore, get_ticket_store

logger = logging.getLogger(__name__)

# Shown if the ticket could not be saved (for example, the database is down),
# so the customer is never told a ticket exists when it does not.
TICKET_FAILED_NOTE = (
    "I couldn't open a support ticket just now. Please call customer service on 1-800-555-0100 "
    "(or the 24/7 fraud line on 1-800-555-0137 if this is urgent)."
)


def run_support_request(
    graph: Any,
    message: str,
    customer_id: str,
    history: list[dict[str, str]] | None = None,
    ticket_store: TicketStore | None = None,
) -> dict[str, Any]:
    """
    Process one customer message from start to finish.

    INPUT:
        graph        - the compiled chatbot flowchart from build_support_graph()
        message      - what the customer typed, e.g. "Show my balance"
        customer_id  - which demo customer is chatting, e.g. "CUST-1001"
        history      - earlier messages in this chat, as a list like
                       [{"role": "user", "content": "..."},
                        {"role": "assistant", "content": "..."}]
                       (optional; an empty list is used if not given)
        ticket_store - where to save tickets (optional; defaults to
                       get_ticket_store(), i.e. Supabase or the local file)

    OUTPUT:
        A dictionary containing every field from SupportState (see graph.py),
        such as "intent", "response", "route_label", "escalated", and "sources", PLUS:
            trace_id       - a 32-character ID for finding this request in the traces
            ticket_id      - e.g. "NS-3F9A1C2B" if the request was escalated, otherwise ""
            ticket_created - True for a new ticket, False if an open one was updated
            handoff_id     - same as ticket_id (kept for older code)
    """
    history = history or []
    tracer = get_tracer()
    started = time.perf_counter()  # stopwatch start, for the response-time metric

    with tracer.start_as_current_span("support.request") as span:
        result = graph.invoke(
            {
                "message": message,
                "customer_id": customer_id,
                "history": history,
                "intent": "general",
                "route_label": "",
                "evidence": "",
                "response": "",
                "escalated": False,
                "escalation_reason": "",
                "category": "",
                "ticket_summary": "",
                "sources": [],
                "model_warning": False,
            }
        )
        span.set_attribute("supportbot.intent", result["intent"])
        span.set_attribute("supportbot.escalated", result["escalated"])
        span.set_attribute("supportbot.demo_mode", True)
        span.set_attribute("supportbot.model_fallback", result["model_warning"])
        trace_id = f"{span.get_span_context().trace_id:032x}"

        result["ticket_id"], result["ticket_created"] = "", False
        if result["escalated"]:
            _open_ticket(result, message, customer_id, history, trace_id, ticket_store or get_ticket_store())

    record_request(
        intent=result["intent"],
        escalated=result["escalated"],
        model_fallback=result["model_warning"],
        duration_seconds=time.perf_counter() - started,
    )

    result["trace_id"] = trace_id
    result["handoff_id"] = result["ticket_id"]
    return result


def _open_ticket(
    result: dict[str, Any],
    message: str,
    customer_id: str,
    history: list[dict[str, str]],
    trace_id: str,
    store: TicketStore,
) -> None:
    """
    Open (or add to) the ticket for an escalated request, and add the ticket
    number to the customer's reply. Updates `result` in place.

    The conversation is saved with personal numbers masked (see safety.py),
    so managers never see full card numbers, PINs, or passwords.
    """
    transcript = [
        {"role": item["role"], "content": mask_pii(item["content"])}
        for item in [*history, {"role": "user", "content": message}]
    ]
    try:
        ticket, created = store.open_ticket(
            customer_id=customer_id,
            category=result["category"],
            summary=result["ticket_summary"],
            transcript=transcript,
            trace_id=trace_id,
        )
    except Exception as exc:
        logger.warning("Could not save the support ticket: %s", exc)
        result["response"] += f"\n\n{TICKET_FAILED_NOTE}"
        return

    result["ticket_id"], result["ticket_created"] = ticket.ticket_id, created
    hours = SEVERITY_SLA_HOURS[get_category(ticket.category).severity]
    deadline = "1 hour" if hours == 1 else f"{hours} hours"
    if created:
        note = (
            f"I've opened ticket **{ticket.ticket_id}**. A manager reviews every ticket (target: within {deadline}) "
            "before a specialist contacts you through your registered contact details. "
            "You can follow it under **My tickets**."
        )
    else:
        note = (
            f"I've added this to your open ticket **{ticket.ticket_id}** ({ticket.status_label.lower()}). "
            "You can follow it under **My tickets**."
        )
    result["response"] += f"\n\n{note}"
