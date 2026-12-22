"""
Tests for the knowledge base (RAG), sensitive-issue detection, and the
ticket approval workflow.

Like the other tests, these run offline: the built-in keyword index stands in
for Supabase pgvector, and tickets go to a temporary SQLite file (see conftest.py).
"""

import sqlite3

import pytest

from supportbot.graph import NO_ANSWER_RESPONSE, _cited_sources, _parse_category, build_support_graph
from supportbot.knowledge import KNOWLEDGE_DIR, chunk_document, load_documents, retrieve
from supportbot.manager_access import is_manager_passcode
from supportbot.safety import detect_sensitive, mask_pii
from supportbot.service import TICKET_FAILED_NOTE, run_support_request
from supportbot.tickets import TicketError, TicketStore, get_ticket_store


# ---------------------------------------------------------------------------
# KNOWLEDGE BASE (RAG)
# ---------------------------------------------------------------------------
def test_documents_include_markdown_and_pdf():
    documents = {document.source_file: document for document in load_documents(KNOWLEDGE_DIR)}
    assert "fees-and-charges.md" in documents
    assert "credit-card-terms.pdf" in documents
    # The PDF's text is readable and its title comes from the PDF itself.
    assert documents["credit-card-terms.pdf"].title == "Northstar credit card terms"
    assert "Grace period" in documents["credit-card-terms.pdf"].text


def test_markdown_is_chunked_by_heading():
    document = next(d for d in load_documents(KNOWLEDGE_DIR) if d.doc_id == "fees-and-charges")
    chunks = chunk_document(document)
    sections = [chunk.section for chunk in chunks]
    assert "Wire transfer fees" in sections
    # The short "fictional document" note under the title is not a passage.
    assert all("Fictional document" not in chunk.content for chunk in chunks)
    assert all(len(chunk.content) <= 1000 for chunk in chunks)


@pytest.mark.parametrize(
    ("question", "expected_doc"),
    [
        ("What is the fee for an international wire?", "fees-and-charges"),
        ("How long does a dispute investigation take?", "disputes-and-fraud"),
        ("What's the penalty for withdrawing a CD early?", "savings-and-deposits"),
        ("What is the grace period on the credit card?", "credit-card-terms"),
    ],
)
def test_retrieval_finds_the_right_document(question, expected_doc):
    result = retrieve(question)
    assert result.backend == "keyword"
    assert expected_doc in [passage.doc_id for passage in result.passages]


@pytest.mark.parametrize("question", ["Give me a recipe for lasagna", "What is the capital of Australia?"])
def test_off_topic_questions_find_nothing(question):
    assert retrieve(question).passages == []


def test_general_question_is_answered_from_documents_with_a_source():
    result = run_support_request(build_support_graph(use_llm=False), "What is the fee for an international wire?", "CUST-1001")
    assert result["intent"] == "general"
    assert "$45" in result["response"]
    assert result["sources"][0]["title"] == "Fees and charges"
    assert not result["escalated"]


def test_bot_says_it_does_not_know_instead_of_guessing():
    result = run_support_request(build_support_graph(use_llm=False), "Give me a recipe for lasagna", "CUST-1001")
    assert result["response"] == NO_ANSWER_RESPONSE
    assert result["sources"] == []


# ---------------------------------------------------------------------------
# SENSITIVE-ISSUE DETECTION AND MASKING
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("message", "category"),
    [
        ("I want to dispute this charge", "fraud"),
        ("I don't recognise this payment", "fraud"),
        ("My card was stolen yesterday", "lost_or_stolen"),
        ("I think my account was hacked", "account_security"),
        ("I want to make a formal complaint", "complaint"),
        ("I lost my job and cannot pay my mortgage", "financial_hardship"),
        ("My mother passed away last week", "bereavement"),
        ("Please delete my personal data", "privacy_request"),
        ("Which stocks should I buy?", "investment_advice"),
        ("Can I talk to a real person?", "human_request"),
        ("I want to end my life", "vulnerable_customer"),
    ],
)
def test_sensitive_issues_are_detected(message, category):
    assert detect_sensitive(message) == category


@pytest.mark.parametrize(
    "message",
    [
        "How long does a dispute investigation take?",
        "How long do you take to answer a complaint?",
        "How do I change my PIN?",
        "What is the fee for an international wire?",
    ],
)
def test_questions_about_policies_are_not_escalated(message):
    # Asking HOW something works is answered from the documents; only asking
    # the bank to ACT on a sensitive issue is escalated.
    assert detect_sensitive(message) is None


def test_personal_numbers_are_masked():
    masked = mask_pii(
        "Card 4111 1111 1111 1234 charged $1,500 on 2026-09-25. My PIN is 4321, email a.b@example.com"
    )
    assert "4111" not in masked and "[number ending 1234]" in masked
    assert "4321" not in masked and "PIN is [removed]," in masked
    assert "[email]" in masked
    # Money and dates are kept.
    assert "$1,500" in masked and "2026-09-25" in masked


def test_model_category_answers_are_parsed():
    assert _parse_category("escalation: lost_or_stolen") == "lost_or_stolen"
    assert _parse_category("Escalation") == "other"


# ---------------------------------------------------------------------------
# TICKETS AND THE MANAGER APPROVAL WORKFLOW
# ---------------------------------------------------------------------------
def _escalate(message="Someone stole my card, number 4111 1111 1111 1234", history=None):
    return run_support_request(build_support_graph(use_llm=False), message, "CUST-1001", history=history)


def test_escalation_ticket_waits_for_approval_with_masked_transcript():
    result = _escalate()
    ticket = get_ticket_store().get(result["ticket_id"])
    assert ticket.status == "pending_approval"
    assert ticket.category == "lost_or_stolen"
    assert ticket.severity == "critical"
    assert "4111" not in ticket.transcript[-1]["content"]
    assert ticket.trace_id == result["trace_id"]
    assert [event.event_type for event in get_ticket_store().events(ticket.ticket_id)] == ["created"]


def test_repeat_message_is_added_to_the_open_ticket():
    first = _escalate("My card was stolen")
    second = _escalate("My card was stolen, please hurry", history=[{"role": "user", "content": "My card was stolen"}])
    assert second["ticket_id"] == first["ticket_id"]
    assert first["ticket_created"] and not second["ticket_created"]
    events = get_ticket_store().events(first["ticket_id"])
    assert [event.event_type for event in events] == ["created", "customer_message"]


def test_full_approval_workflow_is_audited():
    store = get_ticket_store()
    ticket_id = _escalate()["ticket_id"]
    store.transition(ticket_id, "approved", "Priya (manager)", "Approved: card blocked, replacement ordered.")
    store.transition(ticket_id, "in_progress", "Priya (manager)", "Specialist assigned.")
    ticket = store.transition(ticket_id, "resolved", "Priya (manager)", "New card on its way.")
    assert ticket.status == "resolved"
    assert ticket.decided_by == "Priya (manager)"
    assert ticket.decision_note == "New card on its way."
    events = store.events(ticket_id)
    assert [(e.from_status, e.to_status) for e in events] == [
        (None, "pending_approval"),
        ("pending_approval", "approved"),
        ("approved", "in_progress"),
        ("in_progress", "resolved"),
    ]
    assert all(e.actor == "Priya (manager)" for e in events[1:])


def test_rejected_ticket_shows_reason_and_cannot_be_reopened():
    store = get_ticket_store()
    ticket_id = _escalate("I need to speak with a specialist.")["ticket_id"]
    ticket = store.transition(ticket_id, "rejected", "Sam", "Answered in chat; use the app to reset your PIN.")
    assert ticket.status == "rejected"
    with pytest.raises(TicketError):
        store.transition(ticket_id, "approved", "Sam", "Changed my mind")


def test_work_cannot_start_before_approval():
    store = get_ticket_store()
    ticket_id = _escalate()["ticket_id"]
    with pytest.raises(TicketError, match="cannot be moved"):
        store.transition(ticket_id, "resolved", "Sam", "Done")
    assert store.get(ticket_id).status == "pending_approval"


def test_decision_needs_a_name_and_a_note():
    store = get_ticket_store()
    ticket_id = _escalate()["ticket_id"]
    with pytest.raises(TicketError, match="name"):
        store.transition(ticket_id, "approved", "  ", "OK")
    with pytest.raises(TicketError, match="note"):
        store.transition(ticket_id, "approved", "Sam", "")


def test_two_managers_cannot_both_decide(monkeypatch):
    store = get_ticket_store()
    ticket_id = _escalate()["ticket_id"]
    stale = store.get(ticket_id)  # manager B loaded the ticket...
    store.transition(ticket_id, "approved", "Manager A", "Approved")  # ...then A approved it
    monkeypatch.setattr(store, "get", lambda _ticket_id: stale)
    with pytest.raises(TicketError, match="Someone else"):
        store.transition(ticket_id, "rejected", "Manager B", "Rejected")


def test_audit_trail_cannot_be_rewritten(tmp_path):
    store = TicketStore(tmp_path / "audit.db")
    ticket, _ = store.open_ticket("CUST-1001", "fraud", "summary", [{"role": "user", "content": "fraud"}], "trace")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        with store._transaction() as execute:
            execute("delete from ticket_events where ticket_id = %s", (ticket.ticket_id,))


def test_customer_is_told_when_a_ticket_cannot_be_saved():
    class BrokenStore:
        def open_ticket(self, **kwargs):
            raise ConnectionError("database is down")

    result = run_support_request(
        build_support_graph(use_llm=False), "My card was stolen", "CUST-1001", ticket_store=BrokenStore()
    )
    assert result["escalated"]
    assert result["ticket_id"] == ""
    assert TICKET_FAILED_NOTE in result["response"]


def test_manager_passcode():
    assert is_manager_passcode("test-passcode")
    assert not is_manager_passcode("wrong")
    assert not is_manager_passcode("")


def test_only_cited_passages_are_listed_as_sources():
    sources = [{"ref": 1, "title": "A", "section": "a"}, {"ref": 2, "title": "B", "section": "b"}]
    # A desk reply that cites nothing (e.g. a balance answer) lists no sources.
    assert _cited_sources("Your balance is $4,280.65.", sources, "account") == []
    # Only the cited passage is kept, with its original number.
    assert _cited_sources("The fee is $5 [2].", sources, "card") == [sources[1]]
    # A general answer is built only from its passages, so all are kept if none is cited.
    assert _cited_sources("Here is the policy.", sources, "general") == sources
