-- schema.sql - The database tables for the Northstar chatbot demo.
--
-- WHAT THIS FILE DOES
-- Creates the tables in the PostgreSQL database (hosted on Supabase):
--
--   customers     - one row per customer (name, balance, income, card status...)
--   transactions  - one row per transaction, linked to a customer by customer_id
--   kb_documents  - the bank's help documents (knowledge base for RAG)
--   kb_chunks     - short passages of those documents, with their embeddings
--   tickets       - sensitive issues handed to humans, awaiting manager approval
--   ticket_events - the audit trail of every ticket (append-only)
--
-- One customer can have many transactions. This "one-to-many" link is the
-- most common pattern in real banking databases.
--
-- HOW TO RUN IT
--   Option A: python db/setup_db.py   (also loads the demo customers)
--   Option B: paste this file into Supabase -> SQL Editor -> Run
--
-- "if not exists" means running this file twice is safe: existing tables are kept.

-- ---------------------------------------------------------------------------
-- CUSTOMERS TABLE
-- ---------------------------------------------------------------------------
create table if not exists customers (
    customer_id        text primary key,          -- e.g. 'CUST-1001'; must be unique
    name               text not null,             -- e.g. 'Alex Morgan'
    account_type       text not null,             -- e.g. 'Everyday checking'
    account_last_four  text not null,             -- last 4 digits only, never the full number
    balance            numeric(12, 2) not null,   -- money: up to 12 digits, 2 after the decimal point
    monthly_income     numeric(12, 2) not null,
    monthly_debt       numeric(12, 2) not null,
    credit_band        text not null,             -- 'Fair', 'Good', 'Very good', 'Excellent'
    card_status        text not null              -- e.g. 'Active', 'Blocked'
);

-- ---------------------------------------------------------------------------
-- TRANSACTIONS TABLE
-- ---------------------------------------------------------------------------
create table if not exists transactions (
    transaction_id  bigint generated always as identity primary key,  -- automatic number 1, 2, 3...
    customer_id     text not null references customers (customer_id)  -- must match a real customer
                    on delete cascade,                                -- deleting a customer deletes their transactions
    txn_date        date not null,
    description     text not null,
    amount          numeric(12, 2) not null   -- negative = money out, positive = money in
);

-- An index works like a book's index: it lets the database quickly find
-- all transactions for one customer without reading the whole table.
create index if not exists transactions_customer_date_idx
    on transactions (customer_id, txn_date desc);

-- ---------------------------------------------------------------------------
-- SECURITY
-- ---------------------------------------------------------------------------
-- Supabase also exposes tables through a public web API. Turning on
-- "row level security" with no rules blocks that public API from reading
-- these tables. Our app connects directly as the database owner, which is
-- not affected, so the chatbot still works.
alter table customers enable row level security;
alter table transactions enable row level security;


-- ===========================================================================
-- KNOWLEDGE BASE (for RAG: "retrieval-augmented generation")
-- ===========================================================================
-- The bank's help documents (knowledge/ folder) are cut into short passages
-- ("chunks"). Each chunk is stored with an "embedding": a list of 384 numbers
-- that captures its meaning, so passages with a similar meaning to a question
-- can be found even when they use different words.
--
-- pgvector is the PostgreSQL extension that stores embeddings and searches
-- them. Supabase keeps extensions in their own "extensions" schema.
-- Load the documents with: python db/ingest_docs.py
create extension if not exists vector with schema extensions;

create table if not exists kb_documents (
    doc_id           text primary key,          -- file name without extension, e.g. 'fees-and-charges'
    title            text not null,             -- e.g. 'Fees and charges'
    source_file      text not null,             -- e.g. 'fees-and-charges.md'
    content_hash     text not null,             -- fingerprint of the file; unchanged files are not re-embedded
    embedding_model  text not null,             -- e.g. 'nomic-embed-text'
    chunk_count      integer not null,
    updated_at       timestamptz not null default now()
);

create table if not exists kb_chunks (
    chunk_id     text primary key,                                   -- e.g. 'fees-and-charges#3'
    doc_id       text not null references kb_documents (doc_id) on delete cascade,
    chunk_index  integer not null,                                   -- position within the document
    section      text not null,                                      -- heading the passage sits under
    content      text not null,                                      -- the passage text
    -- Its meaning, as a list of numbers: 768 for nomic-embed-text (Ollama),
    -- 384 for bge-small (Hugging Face). No fixed length, so either model fits;
    -- db/ingest_docs.py makes sure all passages use the same model.
    embedding    extensions.vector not null,
    -- Keyword-search version of the text, kept up to date automatically.
    -- Helps with exact terms (e.g. 'SWIFT', 'APY') that meaning search can miss.
    tsv          tsvector generated always as (to_tsvector('english', section || ' ' || content)) stored
);

-- Upgrade a table made by an older version of this file, whose embedding
-- column held exactly 384 numbers. Its fast-search (HNSW) index only works
-- with a fixed length, so it is removed: with a few hundred passages,
-- comparing the question with every passage still takes about a millisecond.
-- (A knowledge base with many thousands of passages would fix the length
-- again and bring the index back.)
drop index if exists kb_chunks_embedding_idx;
do $$
begin
    if exists (select 1 from pg_attribute
               where attrelid = 'kb_chunks'::regclass and attname = 'embedding' and atttypmod <> -1) then
        alter table kb_chunks alter column embedding type extensions.vector;
    end if;
end $$;
-- GIN: an index for fast keyword search.
create index if not exists kb_chunks_tsv_idx on kb_chunks using gin (tsv);

alter table kb_documents enable row level security;
alter table kb_chunks enable row level security;


-- ===========================================================================
-- SUPPORT TICKETS (human handoff with manager approval)
-- ===========================================================================
-- When the chatbot spots a sensitive issue (fraud, a stolen card, a formal
-- complaint, a request for a human, ...), it opens a ticket. A manager must
-- approve or reject it before specialists act on it:
--
--   pending_approval --> approved --> in_progress --> resolved
--                    \-> rejected
create table if not exists tickets (
    ticket_id      text primary key,               -- e.g. 'NS-3F9A1C2B'
    customer_id    text not null,
    category       text not null,                  -- e.g. 'fraud', 'lost_or_stolen', 'human_request'
    severity       text not null check (severity in ('critical', 'high', 'normal')),
    status         text not null check (status in ('pending_approval', 'approved', 'rejected', 'in_progress', 'resolved')),
    summary        text not null,                  -- short case summary for the manager (personal numbers masked)
    transcript     jsonb not null,                 -- the conversation, with personal numbers masked
    trace_id       text not null,                  -- links the ticket to its trace in Grafana
    created_at     timestamptz not null default now(),
    updated_at     timestamptz not null default now(),
    sla_due_at     timestamptz not null,           -- decision deadline, set by severity
    decided_by     text,                           -- manager who approved or rejected
    decided_at     timestamptz,
    decision_note  text                            -- shown to the customer
);

create index if not exists tickets_status_idx on tickets (status, sla_due_at);
create index if not exists tickets_customer_idx on tickets (customer_id, created_at desc);

-- The audit trail: one row per thing that happened to a ticket.
create table if not exists ticket_events (
    event_id     bigint generated always as identity primary key,
    ticket_id    text not null references tickets (ticket_id),
    event_type   text not null,                    -- 'created', 'customer_message', 'approved', 'rejected', ...
    from_status  text,
    to_status    text,
    actor        text not null,                    -- 'chatbot' or the manager's name
    note         text,
    created_at   timestamptz not null default now()
);

create index if not exists ticket_events_ticket_idx on ticket_events (ticket_id, event_id);

-- An audit trail must never be rewritten: this trigger refuses any change
-- or deletion of an existing event, even by the database owner.
create or replace function ticket_events_append_only() returns trigger
language plpgsql as $$
begin
    raise exception 'ticket_events is append-only';
end;
$$;

drop trigger if exists ticket_events_no_change on ticket_events;
create trigger ticket_events_no_change
    before update or delete on ticket_events
    for each row execute function ticket_events_append_only();

alter table tickets enable row level security;
alter table ticket_events enable row level security;
