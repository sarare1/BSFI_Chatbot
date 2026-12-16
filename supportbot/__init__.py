"""Task-specific customer support agents for the BFSI demo.

This folder ("package") holds the brain of the Northstar banking chatbot.
How the files fit together:

    tools.py          - Small "tool" functions that look up balances, loan
                        estimates, and card status, plus built-in demo data
                        used when no database is available.
    db.py             - Reads customer data from the online PostgreSQL
                        database (Supabase) using SQL queries.
    knowledge.py      - The "library" for RAG: reads the bank's help documents
                        (knowledge/ folder), and finds the passages that answer
                        a question (Supabase pgvector, or a built-in keyword index).
    safety.py         - Spots sensitive issues (fraud, a stolen card, a
                        complaint, ...) and masks personal numbers.
    tickets.py        - Support tickets for sensitive issues and the manager
                        approval workflow, with an audit trail.
    manager_access.py - The demo passcode that unlocks the manager console.
    graph.py          - The chatbot's decision flow: work out what the customer
                        wants, pick the right tool or help documents, and write
                        a safe reply.
    service.py        - A single entry point that runs one customer message
                        through the flow, records a trace for monitoring, and
                        opens a ticket when a request is escalated.
    observability.py  - Sets up traces, metrics, and logs, so each request
                        can be followed and inspected later (like a flight
                        recorder), e.g. in Grafana.

The web pages live outside this folder: streamlit_app.py and app_pages/.
The database table design and setup scripts live in the db/ folder.
"""
