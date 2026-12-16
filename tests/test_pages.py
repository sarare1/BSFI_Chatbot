"""
Tests for the two web pages, run "headless" (no browser) with Streamlit's AppTest.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from supportbot.tickets import get_ticket_store

PAGES = Path(__file__).resolve().parent.parent / "app_pages"
TIMEOUT = 30  # seconds; the first run imports the whole chatbot


def test_customer_chat_escalation_shows_ticket():
    app = AppTest.from_file(str(PAGES / "customer_chat.py"), default_timeout=TIMEOUT).run()
    app.chat_input[0].set_value("My card was stolen").run()
    assert not app.exception
    ticket_id = app.session_state["messages"][-1]["ticket_id"]
    assert ticket_id.startswith("NS-")
    # The sidebar's "My tickets" lists the new ticket as awaiting approval.
    sidebar_text = " ".join(md.value for md in app.sidebar.markdown)
    assert ticket_id in sidebar_text


def test_customer_chat_answers_from_documents_with_sources():
    app = AppTest.from_file(str(PAGES / "customer_chat.py"), default_timeout=TIMEOUT).run()
    app.chat_input[0].set_value("What is the fee for an international wire?").run()
    assert not app.exception
    reply = app.session_state["messages"][-1]
    assert "$45" in reply["content"]
    assert reply["sources"]


def test_manager_console_requires_the_passcode():
    app = AppTest.from_file(str(PAGES / "manager_console.py"), default_timeout=TIMEOUT).run()
    app.text_input[0].input("Priya")
    app.text_input[1].input("wrong")
    app.button[0].click().run()
    assert "manager_name" not in app.session_state
    assert app.error[0].value == "That passcode is not correct."

    app.text_input[1].input("test-passcode")
    app.button[0].click().run()
    assert app.session_state["manager_name"] == "Priya"
    assert not app.exception


def test_manager_console_lists_pending_tickets():
    store = get_ticket_store()
    ticket, _ = store.open_ticket(
        "CUST-1002", "complaint", "Formal complaint. Test.", [{"role": "user", "content": "I want to complain"}], "trace"
    )
    app = AppTest.from_file(str(PAGES / "manager_console.py"), default_timeout=TIMEOUT)
    app.session_state["manager_name"] = "Priya"
    app.run()
    assert not app.exception
    assert app.metric[0].value == "1"  # awaiting approval
    assert ticket.ticket_id in app.dataframe[0].value["Ticket"].tolist()
