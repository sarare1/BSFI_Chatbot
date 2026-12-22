# Northstar support chatbot: architecture and execution flow

This document shows how every `.py` file in the project is called, from `streamlit run streamlit_app.py` to the reply on screen, including every branch: AI model or none, database or offline, answered or escalated, and each fallback.

The diagrams use [Mermaid](https://mermaid.js.org). They render on GitHub, and in VS Code's Markdown preview with the *Markdown Preview Mermaid Support* extension. Ready-made images of every diagram (PNG and SVG, numbered to match the sections below) are in [diagrams/](diagrams/).

**Contents**

1. [File map: who calls whom](#1-file-map-who-calls-whom)
2. [App startup](#2-app-startup)
3. [Customer chat page load](#3-customer-chat-page-load)
4. [One customer message, end to end](#4-one-customer-message-end-to-end)
5. [Routing: the classify step](#5-routing-the-classify-step)
6. [Desk answers: account, loan, card](#6-desk-answers-account-loan-card)
7. [General answers: RAG over the help documents](#7-general-answers-rag-over-the-help-documents)
8. [Escalation and ticket creation](#8-escalation-and-ticket-creation)
9. [Manager console](#9-manager-console)
10. [Ticket lifecycle](#10-ticket-lifecycle)
11. [Offline scripts and tests](#11-offline-scripts-and-tests)
12. [Configuration and fallback matrix](#12-configuration-and-fallback-matrix)

---

## 1. File map: who calls whom

Each arrow means "imports and calls". The layers run from the web pages at the top to external services at the bottom.

```mermaid
flowchart TB
    subgraph UI["Web layer (Streamlit)"]
        APP["streamlit_app.py<br/>entry point, navigation"]
        CHAT["app_pages/customer_chat.py<br/>Customer chat page"]
        MGR["app_pages/manager_console.py<br/>Manager console page"]
    end

    subgraph CORE["supportbot/ package"]
        SVC["service.py<br/>run_support_request()"]
        GRAPH["graph.py<br/>LangGraph flow, prompts, LLM"]
        SAFE["safety.py<br/>red flags, categories, PII masking"]
        TOOLS["tools.py<br/>account / loan / card tools, demo data"]
        KNOW["knowledge.py<br/>RAG retrieval, embeddings"]
        TICK["tickets.py<br/>TicketStore, approval workflow"]
        ACCESS["manager_access.py<br/>demo passcode"]
        DB["db.py<br/>PostgreSQL connection and queries"]
        OBS["observability.py<br/>traces, metrics, logs"]
    end

    subgraph SCRIPTS["Command-line scripts"]
        SETUP["db/setup_db.py"]
        INGEST["db/ingest_docs.py"]
        EVAL["eval/run_eval.py"]
    end

    subgraph EXT["External services and files"]
        LLM[("LLM: Hugging Face router<br/>or local Ollama")]
        EMB[("Embeddings: HF bge-small<br/>or Ollama nomic-embed-text")]
        PG[("Supabase PostgreSQL + pgvector")]
        SQLITE[("data/tickets.db<br/>SQLite")]
        DOCS[/"knowledge/*.md, *.pdf"/]
        OTLP[("OTLP collector :4318<br/>or console")]
    end

    APP --> OBS
    APP --> CHAT
    APP --> MGR

    CHAT --> GRAPH
    CHAT --> SVC
    CHAT --> KNOW
    CHAT --> TICK
    CHAT --> TOOLS
    CHAT --> OBS

    MGR --> ACCESS
    MGR --> TICK

    SVC --> GRAPH
    SVC --> SAFE
    SVC --> TICK
    SVC --> OBS

    GRAPH --> SAFE
    GRAPH --> TOOLS
    GRAPH --> KNOW
    GRAPH --> OBS
    GRAPH --> LLM

    TOOLS --> DB
    TOOLS --> OBS
    KNOW --> DB
    KNOW --> OBS
    KNOW --> EMB
    KNOW --> DOCS
    TICK --> DB
    TICK --> SAFE
    TICK --> OBS
    TICK --> SQLITE
    DB --> PG
    OBS --> OTLP

    SETUP --> DB
    SETUP --> TOOLS
    INGEST --> DB
    INGEST --> KNOW
    EVAL --> KNOW
    EVAL --> SAFE
```

| File | Role | Called by |
| --- | --- | --- |
| `streamlit_app.py` | Loads `.env`, starts telemetry, builds the two-page menu | `streamlit run` |
| `app_pages/customer_chat.py` | Chat UI, customer picker, "My tickets" sidebar | `st.navigation` (default page) |
| `app_pages/manager_console.py` | Passcode unlock, ticket queue, approve / reject / start / resolve | `st.navigation` |
| `supportbot/service.py` | One message in, one result out: runs the graph, traces, opens tickets | `customer_chat.py`, tests |
| `supportbot/graph.py` | Classify → route → desk / general / escalation; LLM calls and templates | `service.py`, `customer_chat.py` |
| `supportbot/safety.py` | `detect_sensitive`, sensitive categories and SLAs, `mask_pii` | `graph.py`, `service.py`, `tickets.py`, `run_eval.py` |
| `supportbot/tools.py` | `account_snapshot`, `loan_estimate`, `card_snapshot`, `list_customers`, demo data | `graph.py`, `customer_chat.py`, `setup_db.py` |
| `supportbot/knowledge.py` | Loads and chunks documents, embeds, `retrieve()` (pgvector or keyword) | `graph.py`, `customer_chat.py`, `ingest_docs.py`, `run_eval.py` |
| `supportbot/tickets.py` | `TicketStore` on Supabase or SQLite, state machine, audit trail | `service.py`, both pages |
| `supportbot/manager_access.py` | `is_manager_passcode` against `MANAGER_PASSCODE` | `manager_console.py` |
| `supportbot/db.py` | `DATABASE_URL`, connection, `fetch_customer`, `_query`, `transaction` | `tools.py`, `knowledge.py`, `tickets.py`, scripts |
| `supportbot/observability.py` | OpenTelemetry setup, `get_tracer`, `record_*` metrics | almost every module |

---

## 2. App startup

Streamlit runs `streamlit_app.py` from top to bottom on **every** interaction (click, message). Expensive work is cached so that it happens once.

```mermaid
sequenceDiagram
    autonumber
    actor User as Browser
    participant ST as Streamlit server
    participant APP as streamlit_app.py
    participant ENV as python-dotenv
    participant OBS as observability.py
    participant NAV as st.navigation
    participant PAGE as app_pages/*.py

    User->>ST: open http://localhost:8501
    ST->>APP: run script (every rerun)
    APP->>ENV: load_dotenv() reads .env
    APP->>OBS: setup_telemetry()
    alt OTEL_EXPORTER_OTLP_ENDPOINT set
        OBS-->>OBS: OTLP exporters for traces, metrics, logs
    else not set
        OBS-->>OBS: traces printed to console, no metrics export
    end
    APP->>ST: set_page_config(title, icon)
    APP->>NAV: pages = Customer chat (default), Manager console
    NAV->>PAGE: page.run() for the selected page
    PAGE-->>User: rendered page
```

---

## 3. Customer chat page load

What `app_pages/customer_chat.py` does before any message is sent.

```mermaid
flowchart TD
    START(["customer_chat.py runs"]) --> SS["st.session_state.messages = [] on first load"]
    SS --> LLMS["graph.llm_settings()"]
    LLMS --> P{"LLM_PROVIDER"}
    P -- "ollama" --> OL["Ollama settings<br/>OLLAMA_MODEL, timeout 180 s"]
    P -- "huggingface (default)" --> HFT{"HF_TOKEN set?"}
    HFT -- yes --> HF["Hugging Face settings<br/>HF_MODEL, timeout 60 s"]
    HFT -- no --> NONE["None: simulation mode"]
    P -- "anything else" --> NONE

    OL --> SIDEBAR
    HF --> SIDEBAR
    NONE --> SIDEBAR

    SIDEBAR["Sidebar"] --> CUST["get_customer_list() cached 60 s<br/>→ tools.list_customers()"]
    CUST --> DBQ{"DATABASE_URL set<br/>and reachable?"}
    DBQ -- "yes, has rows" --> SUPA["db.fetch_customer_names()<br/>'Supabase database'"]
    DBQ -- "no / error / empty" --> DEMO["DEMO_CUSTOMERS<br/>'built-in demo data'"]
    SUPA --> BADGES
    DEMO --> BADGES
    BADGES["Status captions:<br/>model label, knowledge.knowledge_source(),<br/>ticket store label, observability.telemetry_mode()"] --> HIST
    HIST["Redraw past messages with sources,<br/>ticket notice, route and trace id"] --> EMPTY{"Chat empty?"}
    EMPTY -- yes --> PILLS["Show suggestion pills"]
    EMPTY -- no --> INPUT
    PILLS --> INPUT["st.chat_input"]
    INPUT --> MSG{"Prompt or pill?"}
    MSG -- yes --> FLOW["Section 4: run the message"]
    MSG -- no --> FRAG
    FLOW --> FRAG["Sidebar fragment 'My tickets'<br/>re-runs every 30 s<br/>→ get_ticket_store().list_tickets(customer)"]
```

The graph itself is built lazily by `get_graph()` (`@st.cache_resource`), which calls `graph.build_support_graph()` → `_build_llm()` once per model name and returns the compiled LangGraph.

---

## 4. One customer message, end to end

The main request path, across all files.

```mermaid
sequenceDiagram
    autonumber
    actor C as Customer
    participant CHAT as customer_chat.py
    participant SVC as service.py
    participant OBS as observability.py
    participant G as graph.py (LangGraph)
    participant SAFE as safety.py
    participant T as tools.py
    participant DB as db.py
    participant K as knowledge.py
    participant LLM as LLM (HF / Ollama)
    participant TK as tickets.py

    C->>CHAT: types a message
    CHAT->>CHAT: append to session_state, take last 8 messages as history
    CHAT->>G: get_graph() (cached build_support_graph)
    CHAT->>SVC: run_support_request(graph, message, customer_id, history)
    SVC->>OBS: get_tracer(), start span "support.request"
    SVC->>G: graph.invoke(initial SupportState)

    G->>SAFE: classify: detect_sensitive(message)
    G->>G: classify_intent(message) keyword rules
    opt no red flag and LLM available
        G->>LLM: _call_llm(purpose="classify")
        LLM-->>G: "account" / "loan" / "card" / "general" / "escalation: fraud"
    end

    alt intent = account / loan / card
        G->>T: account_snapshot / loan_estimate / card_snapshot
        T->>DB: fetch_customer (if DATABASE_URL)
        DB-->>T: row, or error → DEMO_CUSTOMERS
        opt LLM available
            G->>K: retrieve(query, k=2)
        end
        G->>LLM: _respond: _call_llm(purpose="reply")
        G->>G: _cited_sources keeps only cited passages
    else intent = general
        G->>K: retrieve(query, k=4)
        K->>DB: hybrid pgvector + keyword SQL (or keyword index)
        alt passages found
            G->>LLM: _respond: _call_llm(purpose="reply")
        else none relevant
            G-->>G: NO_ANSWER_RESPONSE
        end
    else intent = escalation
        G->>SAFE: get_category(category)
        G->>SAFE: mask_pii(message)
        G->>LLM: _ticket_summary: _call_llm(purpose="ticket_summary")
        G-->>G: fixed safety guidance + NEVER_SHARE_NOTE
    end

    G-->>SVC: final SupportState
    SVC->>SVC: set span attributes (intent, escalated, fallback), trace_id
    opt escalated
        SVC->>SAFE: mask_pii on full transcript
        SVC->>TK: get_ticket_store().open_ticket(...)
        TK->>DB: Supabase transaction, or SQLite
        TK-->>SVC: (ticket, created)
        SVC->>SVC: append "I've opened ticket NS-..." or failure note
    end
    SVC->>OBS: record_request(intent, escalated, fallback, duration)
    SVC-->>CHAT: result + trace_id + ticket_id
    CHAT->>C: reply, sources expander, ticket notice, route | trace
    CHAT->>CHAT: save assistant message to session_state
```

---

## 5. Routing: the classify step

`graph.classify_node`. Safety rules always run first and cannot be overruled by the model.

```mermaid
flowchart TD
    IN(["state.message"]) --> DS["safety.detect_sensitive(message)"]
    IN --> KW["graph.classify_intent(message)<br/>keyword rules, first match wins:<br/>red flag → loan → card → account → general"]
    DS --> RF{"Red flag found?<br/>(fraud, stolen card, complaint,<br/>hardship, human request, ...)"}
    RF -- yes --> ESC["intent = escalation<br/>category = rule category<br/>(the LLM is not asked)"]
    RF -- no --> HAS{"LLM available?"}
    HAS -- no --> RULE["intent = keyword result<br/>model_warning = False"]
    HAS -- yes --> CALL["_call_llm(purpose='classify')<br/>span 'llm.chat'"]
    CALL --> OK{"Call succeeded?"}
    OK -- "no (timeout, 401, 402, ...)" --> WARN1["intent = keyword result<br/>model_warning = True<br/>warning logged"]
    OK -- yes --> PARSE["_parse_intent(reply)"]
    PARSE --> VALID{"One of the five intents?"}
    VALID -- no --> WARN2["intent = keyword result<br/>model_warning = True"]
    VALID -- yes --> ISESC{"escalation?"}
    ISESC -- yes --> CAT["category = _parse_category(reply)"]
    ISESC -- no --> AI["intent = model result"]

    ESC --> ROUTE
    RULE --> ROUTE
    WARN1 --> ROUTE
    WARN2 --> ROUTE
    CAT --> ROUTE
    AI --> ROUTE
    ROUTE{{"Conditional edge on state.intent"}}
    ROUTE --> A["account_node"]
    ROUTE --> L["loan_node"]
    ROUTE --> CD["card_node"]
    ROUTE --> GN["general_node"]
    ROUTE --> EN["escalation_node"]
    A --> END(["END"])
    L --> END
    CD --> END
    GN --> END
    EN --> END
```

Every node is wrapped by `_traced_node()`, so each step shows up as its own span (`node.classify`, `node.account`, ...) in the trace.

---

## 6. Desk answers: account, loan, card

`account_node`, `loan_node` and `card_node` share the same pattern: tool facts plus optional help passages, then `_respond()`.

```mermaid
flowchart TD
    N(["account / loan / card node"]) --> TOOL{"Which desk?"}
    TOOL -- account --> TA["tools.account_snapshot(id)<br/>balance, last transactions"]
    TOOL -- loan --> TL["tools.loan_estimate(id)<br/>illustrative debt-to-income check"]
    TOOL -- card --> TC["tools.card_snapshot(id)<br/>card status"]
    TA --> GC
    TL --> GC
    TC --> GC
    GC["tools.get_customer(id)<br/>span 'customer.lookup'"] --> DBU{"DATABASE_URL set?"}
    DBU -- no --> BI["DEMO_CUSTOMERS[id]<br/>data_source = built_in"]
    DBU -- yes --> FC["db.fetch_customer(id)"]
    FC -- "row found" --> SB["data_source = supabase"]
    FC -- "error" --> FB1["record_data_fallback('db_error')"] --> BI
    FC -- "not found" --> FB2["record_data_fallback('not_found')"] --> BI

    SB --> EV
    BI --> EV
    EV["evidence dict"] --> DP{"LLM available?"}
    DP -- yes --> RET["knowledge.retrieve(query, k=2)<br/>e.g. replacement-card fee"]
    DP -- no --> NOP["passages = []"]
    RET --> RESP
    NOP --> RESP
    RESP["graph._respond()"] --> LL{"LLM available?"}
    LL -- yes --> CALL["_call_llm(purpose='reply')<br/>SYSTEM_PROMPT + last 6 history<br/>+ tool result + numbered passages"]
    CALL -- success --> CIT["_cited_sources():<br/>keep only passages cited as [n]"]
    CALL -- failure --> TPL1["_fallback_response() template<br/>model_warning = True<br/>sources = []"]
    LL -- no --> TPL2["_fallback_response() template<br/>sources = []"]
    CIT --> OUT
    TPL1 --> OUT
    TPL2 --> OUT
    OUT(["route_label, evidence, response,<br/>sources, model_warning"])
```

`_search_query()` adds the previous customer message to short follow-ups (under 6 words), so "and for international ones?" still finds the right passage.

---

## 7. General answers: RAG over the help documents

`general_node` → `knowledge.retrieve()`.

```mermaid
flowchart TD
    Q(["general_node: _search_query(state)"]) --> R["knowledge.retrieve(query, k=4)<br/>span 'rag.retrieve'"]
    R --> EM["embedding_model()"]
    EM --> EP{"EMBEDDING_PROVIDER"}
    EP -- ollama --> OEM["nomic-embed-text"]
    EP -- "huggingface + HF_TOKEN" --> HEM["BAAI/bge-small-en-v1.5"]
    EP -- "no token / unknown" --> NOEM["None"]

    OEM --> CHK
    HEM --> CHK
    NOEM --> KWI
    CHK{"DATABASE_URL set?"} -- no --> KWI
    CHK -- yes --> PGV["_retrieve_pgvector()"]
    PGV --> CNT["db._query: count kb_documents"]
    CNT -- "0 rows" --> EMPTY["record_knowledge_fallback('empty')<br/>'run db/ingest_docs.py'"] --> KWI
    CNT -- "other embedding model" --> ERR
    CNT -- ok --> EQ["_embed_query() (LRU-cached)<br/>→ embed_texts → _embed_ollama / _embed_huggingface"]
    EQ -- error --> ERR["record_knowledge_fallback('error')"] --> KWI
    EQ --> HYB["db._query(_HYBRID_SQL)<br/>meaning top-20 + keyword top-20<br/>reciprocal rank fusion"]
    HYB -- error --> ERR
    HYB --> REL["_is_relevant(): similarity threshold,<br/>or lower threshold + keyword rank"]
    REL --> RES

    KWI["_retrieve_keyword()<br/>KeywordIndex over load_chunks()<br/>knowledge/*.md, *.txt, *.pdf"] --> RES
    RES(["Retrieval(passages, backend)"]) --> FOUND{"Any passages?"}
    FOUND -- no --> NA["record_knowledge_answer(found=False)<br/>reply = NO_ANSWER_RESPONSE<br/>sources = []"]
    FOUND -- yes --> RA["record_knowledge_answer(found=True)<br/>_respond(intent='general', passages)"]
    RA --> LLMQ{"LLM available and succeeds?"}
    LLMQ -- yes --> GEN["Model answers ONLY from passages, cites [n]<br/>_cited_sources(): cited ones,<br/>or all if none cited"]
    LLMQ -- no --> QT["Template quotes the best passage [1]<br/>sources = first passage only"]
```

---

## 8. Escalation and ticket creation

Sensitive requests never get a model-written reply. The customer gets fixed guidance, and a manager has to approve the ticket.

```mermaid
flowchart TD
    E(["escalation_node"]) --> GC["safety.get_category(category or 'other')<br/>label, severity, guidance"]
    GC --> SUM["_ticket_summary()"]
    SUM --> M1["safety.mask_pii(message)"]
    M1 --> HL{"LLM available?"}
    HL -- yes --> SC["_call_llm(purpose='ticket_summary')<br/>on masked last 4 messages"]
    SC -- ok --> M2["mask_pii(summary) again"]
    SC -- fails --> FBS["template: 'Category. Customer wrote: ...'"]
    HL -- no --> FBS
    M2 --> RESP
    FBS --> RESP
    RESP["response = category.guidance + NEVER_SHARE_NOTE<br/>escalated = True"] --> SVC

    SVC["service.run_support_request<br/>sees escalated = True"] --> OT["service._open_ticket()"]
    OT --> TR["transcript = history + message, each mask_pii()"]
    TR --> STORE["tickets.get_ticket_store()"]
    STORE --> WHICH{"DATABASE_URL set?"}
    WHICH -- yes --> SUPA["TicketStore on Supabase<br/>(no silent fallback)"]
    WHICH -- no --> LITE["TicketStore on SQLite<br/>TICKETS_DB_PATH or data/tickets.db"]
    SUPA --> OPEN
    LITE --> OPEN
    OPEN["store.open_ticket()<br/>span 'ticket.open', one transaction"] --> EX{"Open ticket for same<br/>customer + category?"}
    EX -- yes --> UPD["update transcript<br/>event 'customer_message'<br/>created = False"]
    EX -- no --> NEW["insert NS-XXXXXXXX<br/>status pending_approval<br/>SLA due = now + severity hours<br/>event 'created', record_ticket()"]
    OPEN -- "exception (DB down)" --> FAIL["append TICKET_FAILED_NOTE<br/>(call 1-800 number)"]
    UPD --> NOTE2["append 'added to your open ticket NS-...'"]
    NEW --> NOTE1["append 'I've opened ticket NS-...,<br/>manager reviews within N hours'"]
    NOTE1 --> UI
    NOTE2 --> UI
    FAIL --> UI
    UI(["customer_chat shows the notice;<br/>'My tickets' sidebar refreshes every 30 s"])
```

---

## 9. Manager console

`app_pages/manager_console.py`.

```mermaid
flowchart TD
    S(["Manager console page"]) --> CFG{"manager_access.<br/>manager_passcode_configured()?"}
    CFG -- "no MANAGER_PASSCODE" --> LOCK["'Console is locked' notice<br/>st.stop()"]
    CFG -- yes --> SIGNED{"session_state.manager_name set?"}
    SIGNED -- no --> FORM["Unlock form: name + passcode"]
    FORM --> CHK{"name filled and<br/>is_manager_passcode()?<br/>(constant-time compare)"}
    CHK -- no --> ERRF["error message, st.stop()"]
    CHK -- yes --> SET["save manager_name, st.rerun()"]
    SET --> SIGNED
    SIGNED -- yes --> HDR["Header: Refresh / Lock buttons"]
    HDR -- Lock --> DEL["delete manager_name, rerun"]
    HDR --> LIST["tickets.get_ticket_store().list_tickets(limit=500)"]
    LIST -- error --> STOP2["error, st.stop()"]
    LIST --> MET["Metrics: awaiting, critical,<br/>past deadline (is_overdue), with specialists"]
    MET --> FIL["Status filter (segmented control)"]
    FIL --> TBL["st.dataframe, single-row selection"]
    TBL --> DET["Selected ticket: summary, masked transcript,<br/>audit trail via store.events(id)"]
    DET --> BTN["Action buttons from TRANSITIONS<br/>for the current status + required note"]
    BTN --> TRN["store.transition(id, to_status, manager, note)<br/>span 'ticket.transition'"]
    TRN -- "TicketError: no note / not allowed /<br/>changed by someone else" --> ERRT["show error"]
    TRN -- ok --> AUD["update ticket + event row in one transaction;<br/>approve/reject → record_ticket_decision()"]
    AUD --> CUSTV(["Customer sees new status and<br/>decision note in 'My tickets'"])
```

---

## 10. Ticket lifecycle

Defined by `TRANSITIONS` in `tickets.py`. Any other move is refused with a `TicketError`.

```mermaid
stateDiagram-v2
    [*] --> pending_approval: open_ticket() from service.py
    pending_approval --> pending_approval: same customer + category again (transcript updated)
    pending_approval --> approved: approve (manager, note)
    pending_approval --> rejected: reject (manager, note)
    approved --> in_progress: start
    in_progress --> resolved: resolve
    rejected --> [*]
    resolved --> [*]
```

Every move writes a row to `ticket_events` (who, when, from → to, note) in the same transaction as the status change. The update only applies `where status = <old status>`, so if two managers click at once, only the first wins.

---

## 11. Offline scripts and tests

```mermaid
flowchart LR
    subgraph setup["python db/setup_db.py"]
        S1["db.database_url()"] --> S2["run db/schema.sql<br/>(customers, transactions, kb_*, tickets, ticket_events)"]
        S2 --> S3["upsert tools.DEMO_CUSTOMERS<br/>replace their transactions"]
    end

    subgraph ingest["python db/ingest_docs.py [--rebuild]"]
        I1["run db/schema.sql (enables pgvector)"] --> I2["knowledge.load_documents()<br/>knowledge/*.md, *.txt, *.pdf"]
        I2 --> I3["skip unchanged files (hash);<br/>delete removed ones"]
        I3 --> I4["knowledge.chunk_document()"]
        I4 --> I5["knowledge.embed_texts() in batches of 32"]
        I5 --> I6["insert kb_documents + kb_chunks<br/>(with embedding model name)"]
    end

    subgraph evals["python eval/run_eval.py"]
        E1["eval/golden_set.jsonl"] --> E2["knowledge.retrieve()<br/>retrieval hit rate, no-answer accuracy"]
        E1 --> E3["safety.detect_sensitive()<br/>escalation precision / recall"]
    end

    subgraph tests["pytest (offline)"]
        T0["tests/conftest.py<br/>no DATABASE_URL, temp SQLite tickets"] --> T1["test_supportbot.py<br/>routing, tools, graph"]
        T0 --> T2["test_rag_and_tickets.py<br/>chunking, retrieval, safety,<br/>tickets, citations"]
        T0 --> T3["test_pages.py<br/>AppTest drives both pages"]
    end
```

Run order for a full online setup: `setup_db.py` → `ingest_docs.py` → `streamlit run streamlit_app.py`.

---

## 12. Configuration and fallback matrix

The app keeps working when any external service is missing. This table summarizes where each fallback happens.

| Setting / failure | Where it is checked | Behaviour |
| --- | --- | --- |
| `LLM_PROVIDER=ollama` | `graph.llm_settings` | Local model at `OLLAMA_BASE_URL`, 180 s timeout |
| `LLM_PROVIDER=huggingface` + `HF_TOKEN` | `graph.llm_settings` | HF router, `HF_MODEL`, 60 s timeout |
| No model configured | `graph._build_llm` returns `None` | Keyword routing + reply templates; no desk passages |
| LLM call fails (timeout, 401, 402, 400) | `classify_node`, `_respond`, `_ticket_summary` | Keyword intent / template / template summary; `model_warning=True` and the UI caption says so |
| `DATABASE_URL` empty | `db.database_url` | Customers from `DEMO_CUSTOMERS`, keyword RAG, SQLite tickets |
| Database unreachable | `tools.get_customer`, `knowledge.retrieve` | Demo data / keyword index, counted by `record_*_fallback` |
| Database unreachable for **tickets** | `tickets.open_ticket` | **No** silent fallback: customer gets `TICKET_FAILED_NOTE` with phone numbers |
| Knowledge base empty or other embedding model | `knowledge._retrieve_pgvector` | Keyword index; sidebar asks to run `db/ingest_docs.py` |
| No relevant passage | `general_node` | `NO_ANSWER_RESPONSE` instead of guessing |
| `MANAGER_PASSCODE` empty | `manager_access` | Manager console locked |
| `OTEL_EXPORTER_OTLP_ENDPOINT` empty | `observability.setup_telemetry` | Spans printed to console; metrics not exported |

**Telemetry spans in one request:** `support.request` → `node.classify` (→ `llm.chat`) → `node.account|loan|card|general|escalation` (→ `customer.lookup` / `db.query` / `rag.retrieve` / `llm.chat`) → `ticket.open`. Message text, names and balances are never recorded.
