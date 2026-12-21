"""
customer_chat.py - The chat page that customers see.

Page layout:
  - Sidebar : pick a demo customer, see whether the AI is connected and where
              answers come from, a "New conversation" button, and
              "My tickets": the status of this customer's support tickets.
  - Main    : title, disclaimer, past messages (with their sources),
              suggestion buttons, and the chat input box.
"""

from __future__ import annotations

import streamlit as st

from supportbot.graph import build_support_graph, llm_settings
from supportbot.knowledge import knowledge_source
from supportbot.observability import telemetry_mode
from supportbot.service import run_support_request
from supportbot.tickets import STATUS_BADGES, get_ticket_store
from supportbot.tools import list_customers

st.set_page_config(layout="centered")

# Create the memory slot the first time the page loads (later re-runs keep it):
#   messages - the chat so far, as a list of {"role": ..., "content": ...}
st.session_state.setdefault("messages", [])

# Read the AI model settings from environment variables (see llm_settings()):
#   LLM_PROVIDER=ollama      - a model running on this computer (OLLAMA_MODEL)
#   LLM_PROVIDER=huggingface - Hugging Face's cloud (HF_TOKEN, HF_MODEL); the default
# If no model is configured, the app runs in simulation mode.
_llm = llm_settings()
llm_enabled = _llm is not None
model_name = _llm.model if _llm else ""
model_label = _llm.label if _llm else ""


# @st.cache_resource: build the chatbot flowchart once and reuse it on every
# re-run, instead of rebuilding it after every click (which would be slow).
@st.cache_resource
def get_graph(model: str, use_llm: bool):
    """
    INPUT:  model   - AI model name, e.g. "llama3.1:8b"
            use_llm - True if an AI model is configured
    OUTPUT: the ready-to-run chatbot flowchart (see graph.py)
    """
    return build_support_graph(model_name=model or None, use_llm=use_llm)


# @st.cache_data(ttl=60): remember these for 60 seconds, so the database is
# not queried on every click. New customers added in Supabase appear in the
# dropdown within a minute.
@st.cache_data(ttl=60)
def get_customer_list():
    """OUTPUT: (customer ID -> name, data source label), see tools.list_customers()"""
    return list_customers()


@st.cache_data(ttl=60)
def get_knowledge_source() -> str:
    """OUTPUT: where help-document answers come from, see knowledge.knowledge_source()"""
    return knowledge_source()


def show_sources(sources: list[dict]) -> None:
    """Under a reply, list the help-document passages it was based on."""
    if sources:
        with st.expander(f"Sources consulted ({len(sources)})", icon=":material/library_books:"):
            for source in sources:
                st.markdown(f"**[{source['ref']}]** {source['title']} - {source['section']}")


def show_ticket_notice(ticket_id: str, created: bool) -> None:
    """Under an escalated reply, a reminder of the ticket and what happens next."""
    if created:
        st.info(
            f"Ticket `{ticket_id}` is waiting for a manager's approval. Follow it under **My tickets** in the sidebar.",
            icon=":material/confirmation_number:",
        )
    else:
        st.info(f"Added to your open ticket `{ticket_id}`.", icon=":material/confirmation_number:")


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/account_balance: Northstar")
    st.caption("Digital banking support")

    # Dropdown to choose which fictional customer we are pretending to be.
    # It shows "Alex Morgan (CUST-1001)" but stores just "CUST-1001".
    customer_names, data_source = get_customer_list()
    customer_id = st.selectbox(
        "Demo customer",
        options=list(customer_names),
        format_func=lambda key: f"{customer_names[key]} ({key})",
    )

    # Coloured badge: green "LLM connected" or blue "Simulation mode".
    st.badge(
        "LLM connected" if llm_enabled else "Simulation mode",
        icon=":material/online_prediction:" if llm_enabled else ":material/science:",
        color="green" if llm_enabled else "blue",
    )
    st.caption(f"Model: {model_label}" if llm_enabled else "Set LLM_PROVIDER=ollama or HF_TOKEN to enable the LLM")
    st.caption(f"Customer data: {data_source}")
    st.caption(f"Help documents: {get_knowledge_source()}")
    st.caption(f"Tickets: {get_ticket_store().label}")
    st.caption(f"Observability: {telemetry_mode()}")

    # "New conversation" button: wipe the chat, then redraw the page.
    if st.button("New conversation", icon=":material/refresh:", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    st.caption("Demo only. Never enter real account numbers, passwords, PINs, or card details.")


# ---------------------------------------------------------------------------
# MAIN AREA - heading and disclaimer
# ---------------------------------------------------------------------------
st.title("How can we help?")
st.caption("Ask about your account, a loan estimate, card support, or any of our products and fees.")
st.warning(
    "This prototype uses fictional data. Loan estimates are illustrative, not an offer or financial advice.",
    icon=":material/info:",
)

# Quick-start buttons: the button label (left) and the message it sends (right).
suggestions = {
    "Check my account": "Show me my account balance and recent activity.",
    "International wire fees": "How much does it cost to send an international wire?",
    "Card support": "What is the status of my card?",
    "Report a stolen card": "My card was stolen.",
    "Talk to a person": "I need to speak with a specialist.",
}

# Because the page re-runs from the top each time, redraw every earlier
# message. Bot replies also show their sources, ticket, team, and trace ID.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("route"):
            show_sources(message.get("sources", []))
            if message.get("ticket_id"):
                show_ticket_notice(message["ticket_id"], message.get("ticket_created", True))
            st.caption(f"{message['route']} | {message['trace_id']}")

# Show the suggestion buttons only on an empty chat (before the first message).
suggestion = None
if not st.session_state.messages:
    suggestion = st.pills(
        "Common requests",
        options=list(suggestions),
        label_visibility="collapsed",
    )

# The text box at the bottom. "prompt" holds what the user typed, or None.
# submit_mode="disable" greys the box out while a reply is being prepared.
prompt = st.chat_input("Message Northstar", submit_mode="disable")
# If a suggestion button was clicked, use its full message as the prompt.
if suggestion:
    prompt = suggestions[suggestion]


# ---------------------------------------------------------------------------
# HANDLE A NEW MESSAGE
# ---------------------------------------------------------------------------
if prompt:
    # 1. Save and show the customer's message.
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Get the chatbot and gather recent history for context: up to the
    #    8 messages before the one just sent ([:-1] leaves out the new one).
    graph = get_graph(model_name, llm_enabled)
    history = [
        {"role": item["role"], "content": item["content"]}
        for item in st.session_state.messages[:-1][-8:]
    ]

    # 3. Run the chatbot, showing a progress indicator while it works.
    with st.chat_message("assistant", avatar=":material/support_agent:"):
        with st.status("Working on your request", type="compact") as status:
            with st.status("Routing and searching our help documents", type="step"):
                # This is where the real work happens (see service.py).
                result = run_support_request(
                    graph=graph,
                    message=prompt,
                    customer_id=customer_id,
                    history=history,
                )
            with st.status("Preparing a grounded response", type="step"):
                response = result["response"]
            # Change the progress label to show which team answered.
            status.update(
                label=f"Handled by {result['route_label']}",
                state="complete",
            )

        # 4. Show the reply, its sources, any ticket, and the team name and trace ID.
        st.markdown(response)
        show_sources(result["sources"])
        if result["ticket_id"]:
            show_ticket_notice(result["ticket_id"], result["ticket_created"])
        st.caption(f"{result['route_label']} | trace {result['trace_id']}")
        # If the AI failed and a backup template was used, say so.
        if result.get("model_warning"):
            st.caption("The configured model was unavailable; a safe demo response was used.")

    # 5. Save the bot's reply so it is redrawn on the next re-run.
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
            "route": result["route_label"],
            "trace_id": result["trace_id"],
            "sources": result["sources"],
            "ticket_id": result["ticket_id"],
            "ticket_created": result["ticket_created"],
        }
    )


# ---------------------------------------------------------------------------
# SIDEBAR - "My tickets" (drawn last, so a ticket opened just now is included)
# ---------------------------------------------------------------------------
# @st.fragment(run_every="30s"): this section refreshes itself every 30
# seconds without re-running the whole page, so a manager's decision shows
# up for the customer without them doing anything.
@st.fragment(run_every="30s")
def my_tickets(customer: str) -> None:
    st.markdown("#### :material/confirmation_number: My tickets")
    try:
        tickets = get_ticket_store().list_tickets(customer_id=customer, limit=5)
    except Exception:
        st.caption("Tickets are unavailable right now.")
        return
    if not tickets:
        st.caption("No tickets yet. Sensitive requests (such as fraud or a stolen card) open one here.")
        return
    for ticket in tickets:
        with st.container(border=True):
            st.markdown(f"**{ticket.ticket_id}** · {ticket.category_label}")
            color, icon = STATUS_BADGES[ticket.status]
            st.badge(ticket.status_label, color=color, icon=icon)
            if ticket.decision_note and ticket.status != "pending_approval":
                st.caption(f"Update from Northstar: {ticket.decision_note}")
            st.caption(f"Opened {ticket.created_at:%Y-%m-%d %H:%M} UTC")


with st.sidebar:
    my_tickets(customer_id)
