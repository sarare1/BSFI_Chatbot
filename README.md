# Intelligent customer support chatbot for BFSI

A Streamlit demo that routes customer questions to task-specific LangGraph agents for account information, illustrative loan estimates, card support, and specialist escalation. Questions about the bank's products and rules are answered from its help documents with RAG (retrieval-augmented generation) over a Supabase pgvector knowledge base, with citations. Sensitive issues such as fraud, a stolen card, or a complaint open a support ticket that a manager must approve in the **Manager console**. An open-source model hosted on Hugging Face is the optional language model, and customer data can come from an online PostgreSQL database on Supabase. Without a token or database, built-in demo data, a keyword index, a local ticket file, and deterministic responses keep the project runnable offline.

The app has two pages, chosen from the menu at the top: **Customer chat** ([app_pages/customer_chat.py](app_pages/customer_chat.py)) and **Manager console** ([app_pages/manager_console.py](app_pages/manager_console.py)).

## Run locally

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

To enable the language model, create a Hugging Face access token at https://huggingface.co/settings/tokens with the "Make calls to Inference Providers" permission. Copy `.env.example` to `.env` and put the token there (`HF_TOKEN=hf_...`, no quotes or spaces). The app loads `.env` automatically at startup; a value set in the terminal (`$env:HF_TOKEN = "hf_..."`) takes priority. `.env` is git-ignored; keep real tokens out of `.env.example`.

`HF_MODEL` defaults to `meta-llama/Llama-3.1-8B-Instruct`; any chat model available through [Hugging Face Inference Providers](https://huggingface.co/models?inference_provider=all) can be used (for example `google/gemma-3-12b-it`, or `meta-llama/Llama-3.3-70B-Instruct` for more reliable routing at a higher credit cost). Requests go through Hugging Face's OpenAI-compatible router (`https://router.huggingface.co/v1`), so the existing `langchain-openai` client is reused. Do not commit tokens or `.streamlit/secrets.toml`.

Free Hugging Face accounts include only a small monthly inference credit, enough for a handful of test conversations. For a class, each student should use their own token in their own `.env`.

### Running the model locally with Ollama

Instead of Hugging Face, the chat model can run on your own computer with [Ollama](https://ollama.com): free, offline, and no credits needed. Install Ollama, download a model once with `ollama pull llama3.1:8b`, then set this in `.env`:

```
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.1:8b
```

Ollama speaks the same OpenAI API format, at `http://localhost:11434/v1` (change it with `OLLAMA_BASE_URL`). The sidebar shows **Model: llama3.1:8b (local Ollama)**. Smaller models such as `llama3.2:3b` reply faster on laptops without a graphics card, but follow instructions less reliably. Help-document search can run in Ollama too: see **Embedding model** below.

### Troubleshooting

If the sidebar shows "LLM connected" but replies carry a "model was unavailable" note, the app fell back to its built-in replies. The reason is logged as a warning in the terminal running Streamlit:

| Terminal message contains | Meaning | Fix |
| --- | --- | --- |
| `402` / `depleted your monthly included credits` | Free monthly credit used up | Wait for the monthly reset, buy prepaid credit, or use Hugging Face PRO |
| `400` / `model_not_supported` | No provider enabled on your account offers that model | Set `HF_MODEL` to another model |
| `401` / `Invalid credentials` | Token is wrong, expired, or lacks the Inference Providers permission | Create a new token and update `.env` |

Changes to `.env` take effect after restarting Streamlit.

## Database (Supabase PostgreSQL)

Customer profiles and transactions can be stored in a free, hosted [Supabase](https://supabase.com) PostgreSQL database instead of the built-in demo data in [supportbot/tools.py](supportbot/tools.py). The data stays fictional: the app has no customer login, so anyone using it can choose any customer.

| File | Purpose |
| --- | --- |
| [db/schema.sql](db/schema.sql) | Table design: `customers` and `transactions` (one customer has many transactions) |
| [db/setup_db.py](db/setup_db.py) | Creates the tables and loads the demo customers |
| [supportbot/db.py](supportbot/db.py) | SQL queries the chatbot uses to read customer data |

### Setup

1. Sign up at https://supabase.com and create a new project. Choose a region near you and save the database password.
2. In the project, click **Connect** and copy the **Session pooler** connection string (it works on home networks without IPv6).
3. In `.env`, set `DATABASE_URL=` to that string, replacing `[YOUR-PASSWORD]` with your database password.
4. Create the tables and load the demo customers:
   ```powershell
   python db/setup_db.py
   ```
5. Restart Streamlit. The sidebar shows **Customer data: Supabase database**.

To try it out, open **Table Editor** in Supabase, change a customer's `balance` or add a row to `transactions`, then ask the bot for that customer's balance. Changes appear straight away; new customers appear in the dropdown within a minute. Running `python db/setup_db.py` again resets the demo customers to their original values.

### How it behaves

- **Database first, built-in data as backup.** If `DATABASE_URL` is empty, the database cannot be reached within 5 seconds, or a customer is missing from it, the app uses the built-in demo data and logs a warning in the terminal. The sidebar shows which source the customer list came from.
- **Free projects pause** after about a week without activity. Open the Supabase dashboard and click **Restore project** before a class.
- **Security:** `schema.sql` turns on row level security, so Supabase's public web API cannot read the tables. The app connects directly with the database password, so keep `DATABASE_URL` in `.env` only. Queries use placeholders (`%s`) rather than pasting text into SQL, which prevents SQL injection.
- **Tests** always use the built-in data, so `pytest` runs offline.

## Knowledge base (RAG)

Questions such as "What does an international wire cost?" are answered from the bank's own help documents, not from the language model's memory, so the bot cannot invent fees or rules. All documents in [knowledge/](knowledge/) are fictional.

**How it works:**

1. **Ingest** ([db/ingest_docs.py](db/ingest_docs.py)): every `.md`, `.txt`, and `.pdf` file in `knowledge/` is cut into short passages ("chunks"). Markdown is split at `##` headings; PDFs are split by page and sentence. Each passage is turned into an *embedding* (a list of numbers describing its meaning) with an open-source embedding model (see **Embedding model** below), and stored in Supabase with the [pgvector](https://github.com/pgvector/pgvector) extension (`kb_documents` and `kb_chunks` tables).
2. **Retrieve** ([supportbot/knowledge.py](supportbot/knowledge.py)): the question is embedded the same way. One SQL query combines *meaning search* (nearest embeddings) with *keyword search* (PostgreSQL full-text search, good for exact terms like "SWIFT" or "APY") and merges the two rankings.
3. **Relevance gate:** a passage is used only if its meaning-similarity is at least 0.62, or at least 0.55 with a strong keyword match. If nothing passes, the bot says it doesn't know and offers a specialist, instead of guessing.
4. **Generate:** the passages are numbered and given to the language model, which must answer only from them and cite them as `[1]`, `[2]`. The chat lists them under **Sources consulted**.

Account, loan, and card questions also get the two most relevant passages next to their tool result, so "How much is a replacement card?" gets the fee, not only the card's status.

### Setup

Needs `DATABASE_URL` and an embedding model in `.env` (see the sections above and below). Then:

```powershell
python db/ingest_docs.py
```

This turns on pgvector, creates the tables, and loads the documents. The sidebar then shows **Help documents: Supabase pgvector, nomic-embed-text (54 passages)**. To add or change a document, edit `knowledge/` and run the script again: unchanged files are skipped, and documents whose files were deleted are removed. `--rebuild` re-embeds everything.

### Embedding model

`EMBEDDING_PROVIDER` in `.env` picks the model:

| `EMBEDDING_PROVIDER` | Model | Numbers per passage | Needs |
| --- | --- | --- | --- |
| `ollama` | [`nomic-embed-text`](https://ollama.com/library/nomic-embed-text), on this computer | 768 | Ollama and `ollama pull nomic-embed-text` |
| `huggingface` (default) | [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), in the cloud | 384 | `HF_TOKEN` and Inference Providers credit |

Passages and questions must be embedded with the same model, so after changing `EMBEDDING_PROVIDER` run `python db/ingest_docs.py` again: it notices the new model and re-embeds every document. Until then the app uses the keyword index and the sidebar says so. Each model has its own relevance cut-offs in [supportbot/knowledge.py](supportbot/knowledge.py), tuned with `python eval/run_eval.py`. With `nomic-embed-text` it found the right document for 19 of 20 test questions and correctly found nothing for 5 of 5 off-topic ones.

**Offline backup:** without `DATABASE_URL` or an embedding model, or if the knowledge base cannot be reached, a built-in keyword index (BM25) over the same files is used, and the sidebar shows **built-in keyword index**. Without a language model, the bot quotes the best passage instead of writing a reply.

### Measuring quality

```powershell
python eval/run_eval.py
```

Runs the 35 questions in [eval/golden_set.jsonl](eval/golden_set.jsonl) and reports the retrieval hit rate (right document found), no-answer accuracy (off-topic questions correctly find nothing), and escalation precision and recall. With pgvector, the sample documents score 20/20, 5/5, and 10/10; the keyword backup finds 17/20. Those questions were also used to choose the thresholds, so add new questions when you add documents.

## Sensitive issues and manager approval

Some requests must never be handled by the bot alone. [supportbot/safety.py](supportbot/safety.py) lists them, each with a severity and a pre-approved safety message the customer sees at once:

| Category | Severity | Example |
| --- | --- | --- |
| Customer in distress | critical | "I want to end my life" |
| Suspected fraud | critical | "I don't recognise this charge", "I want to dispute this charge" |
| Lost or stolen card or device | critical | "My card was stolen" |
| Account security | critical | "I think my account was hacked" |
| Formal complaint | high | "I want to make a formal complaint" |
| Financial hardship | high | "I lost my job and can't pay my loan" |
| Bereavement | high | "My father passed away" |
| Privacy request | normal | "Please delete my personal data" |
| Personal investment advice | normal | "What should I invest in?" |
| Asked for a person | normal | "Can I talk to a real person?" |

Keyword rules detect these **before** the language model runs, and the model cannot overrule them. The model can additionally flag requests the rules miss. Questions *about* a policy ("How long does a dispute take?") are answered from the documents; only asking the bank to *act* on a sensitive issue is escalated.

### The ticket workflow

An escalated request opens a ticket ([supportbot/tickets.py](supportbot/tickets.py)), and the customer gets its number:

```
pending_approval --approve--> approved --start--> in_progress --resolve--> resolved
        |
        +--------reject-----> rejected
```

- **Approval before action:** specialists act only on approved tickets. The customer's *safety guidance* (freeze the card, call the fraud line) is never delayed by approval.
- **Deadlines by severity:** a manager should decide within 1 hour (critical), 4 hours (high), or 24 hours (normal). The console flags tickets past their deadline.
- **Audit trail:** every step is recorded in `ticket_events` (who, when, from which status to which, and the note) in the same all-or-nothing transaction as the status change. A database trigger blocks changing or deleting past events.
- **No duplicates:** repeating "my card was stolen" adds to the customer's open ticket instead of opening another.
- **Two managers at once:** if two managers decide the same ticket at the same moment, only the first decision counts; the second is told to reload.
- **Privacy:** the conversation is saved with card and account numbers reduced to their last four digits, and PINs, passwords, codes, and email addresses removed. The language model drafts a short case summary from the masked text.
- **Customer view:** **My tickets** in the chat sidebar shows each ticket's status and the manager's note, refreshing every 30 seconds.

Tickets are stored in Supabase (`tickets` and `ticket_events` tables) when `DATABASE_URL` is set, otherwise in a local SQLite file (`data/tickets.db`). If the database is configured but down, the bot does **not** fall back silently: it tells the customer the ticket could not be opened and gives the phone number, so tickets never end up where managers are not looking.

### Manager console

1. Set a passcode in `.env`: `MANAGER_PASSCODE=choose-something`, then restart Streamlit.
2. Open **Manager console** from the top menu and enter your name and the passcode.
3. Pick a ticket from the queue (most urgent deadline first), read the summary, masked conversation, and audit trail, then **Approve** or **Reject** with a note. The customer sees the note under **My tickets**. Approved tickets then move through **Start work** and **Mark resolved**.

> **Demo sign-in only.** The passcode is one shared secret and the name is not verified. A production system needs real sign-in (for example Supabase Auth or the bank's single sign-on) with a manager role checked on every action; [supportbot/manager_access.py](supportbot/manager_access.py) is the one place to change.

## Observability

Observability means being able to see what the app did, and why, after the fact. This project uses [OpenTelemetry](https://opentelemetry.io/), the industry-standard library, to record three kinds of information ("signals"), and [Grafana LGTM](https://github.com/grafana/docker-otel-lgtm) to store and show them.

### Key terms

| Signal | What it answers | In this project | Stored in (LGTM) |
| --- | --- | --- | --- |
| **Traces** | "What happened in *this one* request, step by step, and how long did each step take?" | One trace per chat message, with child spans (see below) | **Tempo** |
| **Metrics** | "How many, how often, how fast, over time?" | Request counts, escalations, AI fallbacks, response time, database fallbacks | **Prometheus** |
| **Logs** | "What notable event happened, in words?" | Warnings such as "Reply generation by the model failed: 402 ..." | **Loki** |

**Grafana** is the dashboard that shows all three. LGTM stands for **L**oki, **G**rafana, **T**empo, **M**imir/Prometheus, all packed into one Docker container.

The code lives in [supportbot/observability.py](supportbot/observability.py) (setup and metrics), [supportbot/service.py](supportbot/service.py) (the request span), [supportbot/graph.py](supportbot/graph.py) (step and AI spans), [supportbot/tools.py](supportbot/tools.py) and [supportbot/db.py](supportbot/db.py) (data spans).

### What is recorded

**Trace of one request** (example: a loan question answered by the AI):

```
support.request            23.0 s   intent=loan, escalated=false, model_fallback=false
├─ node.classify            1.3 s
│  └─ llm.chat              1.3 s   purpose=classify, model, token counts
└─ node.loan               21.6 s
   ├─ customer.lookup       0.2 s   data_source=supabase
   │  ├─ db.query           0.1 s   SQL text (placeholders only), rows returned
   │  └─ db.query           0.1 s
   ├─ customer.lookup       0.3 s
   │  └─ ...
   └─ llm.chat             21.1 s   purpose=reply   <- the slow step
```

A failed step (for example the AI model returning an error) is marked as an error, shown in red.

**Metrics** (names as they appear in Grafana / Prometheus):

| Metric | Meaning | Labels |
| --- | --- | --- |
| `supportbot_requests_total` | Requests handled | `intent`, `escalated`, `model_fallback` |
| `supportbot_request_duration_seconds` | Response time (histogram: averages and percentiles) | `intent` |
| `supportbot_data_fallbacks_total` | Times built-in demo data replaced the database | `reason` (`db_error`, `not_found`) |
| `supportbot_knowledge_answers_total` | Help-document questions, by whether relevant passages were found (a rising `found="false"` share means documents are missing) | `found` |
| `supportbot_knowledge_fallbacks_total` | Times the keyword index replaced the Supabase knowledge base | `reason` (`error`, `empty`) |
| `supportbot_tickets_total` | Tickets opened | `category`, `severity` |
| `supportbot_ticket_decision_duration_seconds` | Time from ticket creation to approve/reject | `decision`, `severity` |

**Logs**: warnings from the chatbot's code. Each log carries the trace ID of the request it happened in, so Grafana can jump from a log line to its trace.

**Privacy:** message text, customer names, customer IDs, and balances are never recorded; only labels such as the intent. Configure and secure the backend before using this with any real customer data.

### Option 1: Terminal (default, no setup)

Leave `OTEL_EXPORTER_OTLP_ENDPOINT` empty in `.env`. Traces print as JSON in the terminal running Streamlit, logs print as plain text, and metrics are not sent anywhere. The sidebar shows **Observability: local console traces**.

### Option 2: Grafana LGTM dashboard (requires Docker)

1. Start Docker Desktop, then run (Grafana is mapped to port **3001** here; use `-p 3000:3000` if port 3000 is free on your computer):
   ```powershell
   docker run -d --name lgtm -p 3001:3000 -p 4317:4317 -p 4318:4318 --restart unless-stopped grafana/otel-lgtm:0.11.10
   ```
   Wait about a minute for it to start.
2. In `.env`, set `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318`.
3. Restart Streamlit. The sidebar shows **Observability: OTLP exporter**.
4. Send a few chat messages, then open **http://localhost:3001** and go to **Explore** (compass icon). If asked to log in, use `admin` / `admin`.
   - **Traces:** choose **Tempo** → **Search** → Service name `northstar-supportbot` → **Run query**. Click a trace ID to see the step-by-step timeline.
   - **Metrics:** choose **Prometheus**, type a query such as `sum by (intent) (supportbot_requests_total)`, then **Run query**. For the 95th-percentile response time: `histogram_quantile(0.95, sum by (le) (rate(supportbot_request_duration_seconds_bucket[5m])))`.
   - **Logs:** choose **Loki**, enter `{service_name="northstar-supportbot"}`, then **Run query**. Expand a log line to see its `trace_id`.

Metrics are sent every 10 seconds, so charts can lag slightly behind the chat. If the endpoint is set but LGTM is not running, the chat still works, but telemetry is lost and the terminal may show connection errors. To return to Option 1, clear the value in `.env` and restart Streamlit. Stop LGTM with `docker stop lgtm` (start it again with `docker start lgtm`), or remove it with `docker rm -f lgtm`.

### Other backends

Because OpenTelemetry is a standard, the same app can send to other tools by changing `OTEL_EXPORTER_OTLP_ENDPOINT` (and, for hosted services, adding their API key), with no code changes. [Jaeger](https://www.jaegertracing.io/) is a lighter option that shows **traces only** (no metrics or logs); it listens on the same port `4318` and has a Windows build that runs without Docker. Hosted options include Grafana Cloud, Honeycomb, and Datadog; these send telemetry off your computer.

## Checks

```powershell
pytest
```

## Demo boundaries

- All customer profiles, balances, transactions, and loan inputs are fictional.
- The loan screen is a fixed-assumption illustration, not underwriting, an offer, approval, or personalized financial advice.
- Tickets and the manager console are a demo workflow: the manager passcode is shared, customers are not signed in, and no specialist is actually contacted. Production use requires authenticated identity for customers and staff, consent, a real case-management integration, audited tool access, and human-review procedures.
- The help documents, fees, rates, and phone numbers are fictional (phone numbers use the reserved 555-01xx range).
- Never enter real account numbers, card details, passwords, PINs, or one-time codes.
