"""
knowledge.py - The chatbot's "library": finds help-document passages that answer a question.

WHAT THIS FILE DOES
-------------------
This is the "R" in RAG (retrieval-augmented generation). Instead of letting
the AI model answer bank questions from memory (where it might invent fees
or rules), we first LOOK UP the relevant passages in the bank's own help
documents, then ask the model to answer using only those passages.

    knowledge/*.md, *.txt, *.pdf        (the bank's help documents)
            |  db/ingest_docs.py: cut into passages ("chunks"), turn each
            |  into an embedding, store in Supabase (pgvector)
            v
    question --> embed --> find the most similar passages --> the answer's evidence

KEY TERMS
---------
  Chunk      : a short passage (a few paragraphs) from one document.
  Embedding  : a list of numbers (768 for nomic-embed-text) describing what a text MEANS. Texts with
               similar meanings get similar numbers, so "How much to send
               money abroad?" finds the passage about international wire fees
               even though the words differ.
  Similarity : how close two embeddings are, from 0 (unrelated) to 1 (same
               meaning). Passages below MIN_SIMILARITY are ignored, so the
               bot says "I don't know" instead of guessing.

TWO WAYS TO SEARCH
------------------
  - Supabase pgvector (when DATABASE_URL is set, an embedding model is
    available - EMBEDDING_PROVIDER=ollama, or HF_TOKEN - and the documents
    have been loaded with that model): meaning search combined with keyword search.
  - Built-in keyword index (otherwise, or if the database fails): scores
    passages by shared words. Needs no internet, so tests and offline demos work.
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import httpx
from opentelemetry import trace
from pypdf import PdfReader

from supportbot import db
from supportbot.observability import record_knowledge_fallback

logger = logging.getLogger(__name__)
_tracer = trace.get_tracer("northstar.supportbot")

# Folder holding the bank's help documents.
KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"
SUPPORTED_SUFFIXES = (".md", ".txt", ".pdf")

# ---------------------------------------------------------------------------
# EMBEDDING MODEL (EMBEDDING_PROVIDER picks one of two)
# ---------------------------------------------------------------------------
# Every passage and every question must be embedded with the SAME model:
# numbers from two different models cannot be compared. Switching models
# therefore means running db/ingest_docs.py again (it notices the change).


@dataclass(frozen=True)
class EmbeddingModel:
    """
    One embedding model and how to use it.
        provider        - "ollama" (on this computer) or "huggingface" (cloud)
        name            - the model's name, stored with each document in kb_documents
        dimensions      - how many numbers it turns a text into
        query_prefix    - added in front of a customer QUESTION
        document_prefix - added in front of a PASSAGE
        min_similarity, min_similarity_with_keywords - see SEARCH SETTINGS below;
                          every model spreads its similarity scores differently
    """

    provider: str
    name: str
    dimensions: int
    query_prefix: str
    document_prefix: str
    min_similarity: float
    min_similarity_with_keywords: float


# nomic-embed-text: a free, open-source model that runs locally in Ollama
# ("ollama pull nomic-embed-text"). It turns any text into 768 numbers and
# expects every text to start with what it is: a question or a passage.
OLLAMA_EMBEDDING = EmbeddingModel(
    provider="ollama",
    name="nomic-embed-text",
    dimensions=768,
    query_prefix="search_query: ",
    document_prefix="search_document: ",
    # Tested with eval/golden_set.jsonl: on-topic questions scored 0.625-0.874,
    # off-topic ones up to 0.616 ("price of bitcoin") but never with a strong
    # keyword match. On-topic questions below 0.65 all had a strong keyword match.
    min_similarity=0.65,
    min_similarity_with_keywords=0.55,
)

# bge-small: a small, open-source model hosted on Hugging Face (uses the same
# HF_TOKEN as the chat model). It turns any text into 384 numbers, and finds
# passages best when a QUESTION starts with an instruction sentence.
HF_EMBEDDING = EmbeddingModel(
    provider="huggingface",
    name="BAAI/bge-small-en-v1.5",
    dimensions=384,
    query_prefix="Represent this sentence for searching relevant passages: ",
    document_prefix="",
    min_similarity=0.62,
    min_similarity_with_keywords=0.55,
)

HF_EMBEDDING_URL = f"https://router.huggingface.co/hf-inference/models/{HF_EMBEDDING.name}/pipeline/feature-extraction"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
EMBED_BATCH_SIZE = 32


def embedding_model() -> EmbeddingModel | None:
    """
    Which embedding model to use, from EMBEDDING_PROVIDER in .env.

    INPUT:  none (reads EMBEDDING_PROVIDER, and HF_TOKEN for Hugging Face)
    OUTPUT: the model, or None if none is available (then only the built-in
            keyword index is used)
    """
    provider = (os.getenv("EMBEDDING_PROVIDER") or "huggingface").strip().casefold()
    if provider == "ollama":
        return OLLAMA_EMBEDDING
    if provider in ("huggingface", "hf"):
        return HF_EMBEDDING if os.getenv("HF_TOKEN") else None
    logger.warning("Unknown EMBEDDING_PROVIDER %r (use 'ollama' or 'huggingface'); using keyword search only.", provider)
    return None


# ---------------------------------------------------------------------------
# SEARCH SETTINGS
# ---------------------------------------------------------------------------
MAX_CHUNK_CHARS = 1000  # about 150-250 words per passage
TOP_K = 4  # how many passages to hand to the AI model
# When is a passage relevant enough to use? (similarity runs from 0 to 1)
#   - its meaning-similarity is at least the model's min_similarity, OR
#   - its similarity is at least min_similarity_with_keywords AND it strongly
#     matches the question's words (keyword rank of MIN_KEYWORD_RANK or more).
# The two similarity limits belong to each model (see EmbeddingModel above).
# They were chosen by testing on-topic and off-topic questions (see
# eval/run_eval.py). For bge-small: on-topic questions scored 0.59-0.90,
# off-topic ones ("price of bitcoin") up to 0.61 but without a strong keyword match.
MIN_KEYWORD_RANK = 0.4
# The built-in keyword index's equivalent: a minimum score, and a minimum
# share of the question's meaningful words that a passage must contain.
MIN_KEYWORD_SCORE = 3.5
MIN_KEYWORD_COVERAGE = 0.34


@dataclass(frozen=True)
class Document:
    """One help document, read from the knowledge/ folder."""

    doc_id: str  # file name without extension, e.g. "fees-and-charges"
    title: str  # e.g. "Fees and charges"
    source_file: str  # e.g. "fees-and-charges.md"
    text: str  # the full text (Markdown for .md files)
    pages: tuple[str, ...] = ()  # PDF only: the text of each page


@dataclass(frozen=True)
class Chunk:
    """One passage of a document, the unit that is searched."""

    chunk_id: str  # e.g. "fees-and-charges#3"
    doc_id: str
    title: str  # the document's title
    section: str  # the heading the passage sits under (or "Page 2" for PDFs)
    content: str

    def embedding_text(self) -> str:
        # The title and heading are included so a passage like "Free for the
        # first replacement each year" keeps its context ("Cards - Lost, stolen...").
        return f"{self.title} - {self.section}\n{self.content}"


@dataclass(frozen=True)
class Passage:
    """A search result: a chunk plus how well it matched the question."""

    doc_id: str
    title: str
    section: str
    content: str
    score: float  # similarity (pgvector) or keyword score (built-in index)


@dataclass(frozen=True)
class Retrieval:
    """
    Everything one search returns.
        passages - the relevant passages, best first (empty = nothing relevant found)
        backend  - "pgvector" or "keyword" (which search was used)
    """

    passages: list[Passage]
    backend: str


# ---------------------------------------------------------------------------
# READING AND CHUNKING DOCUMENTS
# ---------------------------------------------------------------------------
def load_documents(folder: Path = KNOWLEDGE_DIR) -> list[Document]:
    """
    Read every supported file in the knowledge folder.

    INPUT:  folder - where the documents are (default: knowledge/)
    OUTPUT: a list of Document objects, sorted by file name
    """
    documents = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES or path.name.startswith(("_", ".")):
            continue
        if path.suffix.lower() == ".pdf":
            reader = PdfReader(path)
            pages = tuple(page.extract_text() or "" for page in reader.pages)
            metadata_title = reader.metadata.title if reader.metadata else None
            title = metadata_title or _title_from_filename(path)
            documents.append(Document(path.stem, title, path.name, "\n".join(pages), pages))
        else:
            text = path.read_text(encoding="utf-8")
            heading = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
            title = heading.group(1).strip() if heading else _title_from_filename(path)
            documents.append(Document(path.stem, title, path.name, text))
    return documents


def _title_from_filename(path: Path) -> str:
    # "credit-card-terms.pdf" -> "Credit card terms"
    return path.stem.replace("-", " ").replace("_", " ").capitalize()


def chunk_document(document: Document) -> list[Chunk]:
    """
    Cut one document into passages of at most MAX_CHUNK_CHARS characters.

    INPUT:  document - a Document from load_documents()
    OUTPUT: its chunks, in reading order

    Markdown/text files are cut at "## " headings first, so a passage never
    mixes two topics, then long sections are split between paragraphs.
    PDFs have no reliable headings, so each page is split between sentences.
    """
    sections: list[tuple[str, list[str]]] = []  # (heading, paragraphs)
    if document.pages:
        for number, page in enumerate(document.pages, start=1):
            sentences = re.split(r"(?<=[.!?])\s+", " ".join(page.split()))
            sections.append((f"Page {number}", [s for s in sentences if s]))
    else:
        heading, paragraphs = document.title, []
        for block in re.split(r"\n\s*\n", document.text):
            block = block.strip()
            if not block or block.startswith("# "):
                continue
            if block.startswith("## "):
                sections.append((heading, paragraphs))
                heading, paragraphs = block[3:].strip(), []
            else:
                paragraphs.append(block)
        sections.append((heading, paragraphs))

    chunks: list[Chunk] = []
    for heading, paragraphs in sections:
        # Skip the short note under the title (e.g. "Fictional document for
        # the Northstar Bank demo."): it is not useful to search.
        if heading == document.title and sum(len(p) for p in paragraphs) < 200:
            continue
        for content in _pack(paragraphs):
            chunks.append(Chunk(f"{document.doc_id}#{len(chunks)}", document.doc_id, document.title, heading, content))
    return chunks


def _pack(pieces: list[str]) -> list[str]:
    """
    Join paragraphs (or sentences) into passages no longer than MAX_CHUNK_CHARS.
    A single piece that is already too long becomes a passage on its own.
    """
    packed, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > MAX_CHUNK_CHARS:
            packed.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        packed.append(current)
    return packed


def load_chunks(folder: Path = KNOWLEDGE_DIR) -> list[Chunk]:
    """INPUT: the knowledge folder.  OUTPUT: every chunk of every document."""
    return [chunk for document in load_documents(folder) for chunk in chunk_document(document)]


# ---------------------------------------------------------------------------
# EMBEDDINGS
# ---------------------------------------------------------------------------
def embed_texts(texts: list[str], is_query: bool = False) -> list[list[float]]:
    """
    Turn texts into embeddings using the model chosen by embedding_model().

    INPUT:
        texts    - the texts to embed
        is_query - True for a customer question, False for passages (each
                   gets the model's matching prefix)
    OUTPUT:
        one list of numbers per text (768 for nomic-embed-text, 384 for bge-small)
    Raises an error if no model is available or the request fails.
    """
    model = embedding_model()
    if model is None:
        raise RuntimeError("No embedding model: set EMBEDDING_PROVIDER=ollama, or HF_TOKEN for Hugging Face")
    prefix = model.query_prefix if is_query else model.document_prefix
    texts = [prefix + text for text in texts]
    vectors: list[list[float]] = []
    with _tracer.start_as_current_span("rag.embed") as span:
        span.set_attribute("supportbot.embedding_model", model.name)
        span.set_attribute("supportbot.texts", len(texts))
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[start : start + EMBED_BATCH_SIZE]
            vectors.extend(_embed_ollama(batch) if model.provider == "ollama" else _embed_huggingface(batch))
    return vectors


def _embed_ollama(batch: list[str]) -> list[list[float]]:
    # Ollama's embedding address, on the same server as the chat model
    # (OLLAMA_BASE_URL ends in "/v1"). The first call also loads the model.
    base = (os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_URL).rstrip("/").removesuffix("/v1")
    url = base + "/api/embed"
    response = httpx.post(url, json={"model": OLLAMA_EMBEDDING.name, "input": batch}, timeout=120)
    response.raise_for_status()
    return response.json()["embeddings"]


def _embed_huggingface(batch: list[str]) -> list[list[float]]:
    response = _post_hf_embeddings(batch)
    if response.status_code == 503:  # the model was asleep and is loading; try once more
        response = _post_hf_embeddings(batch)
    response.raise_for_status()
    return response.json()


def _post_hf_embeddings(batch: list[str]) -> httpx.Response:
    return httpx.post(
        HF_EMBEDDING_URL,
        headers={"Authorization": f"Bearer {os.getenv('HF_TOKEN')}"},
        json={"inputs": batch, "normalize": True},
        timeout=30,
    )


def to_pgvector(vector: list[float]) -> str:
    """Write an embedding in pgvector's text format: "[0.1,0.2,...]"."""
    return "[" + ",".join(f"{value:.6f}" for value in vector) + "]"


# ---------------------------------------------------------------------------
# SEARCH
# ---------------------------------------------------------------------------
def retrieve(question: str, k: int = TOP_K) -> Retrieval:
    """
    Find the help-document passages that best answer a question.

    INPUT:
        question - the customer's question, e.g. "How much is an international wire?"
        k        - the most passages to return
    OUTPUT:
        A Retrieval. Its passages list is empty when nothing is relevant enough,
        which tells the bot to say it does not know.

    Uses Supabase pgvector when possible, otherwise the built-in keyword index.
    Only document IDs and scores go into the trace, never the passage text.
    """
    with _tracer.start_as_current_span("rag.retrieve") as span:
        result = None
        model = embedding_model()
        if db.database_url() and model is not None:
            try:
                result = _retrieve_pgvector(question, k, model)
            except Exception as exc:
                logger.warning("Knowledge base search failed, using the built-in keyword index: %s", exc)
                record_knowledge_fallback("error")
            else:
                if result is None:
                    logger.warning("Knowledge base is empty (run db/ingest_docs.py); using the built-in keyword index")
                    record_knowledge_fallback("empty")
        if result is None:
            result = _retrieve_keyword(question, k)
        span.set_attribute("supportbot.rag_backend", result.backend)
        span.set_attribute("supportbot.rag_passages", len(result.passages))
        span.set_attribute("supportbot.rag_doc_ids", [p.doc_id for p in result.passages])
        if result.passages:
            span.set_attribute("supportbot.rag_top_score", result.passages[0].score)
        return result


# Hybrid search in one SQL statement:
#   1. "by_meaning": the 20 passages whose embeddings are closest to the question's
#   2. "by_keyword": the 20 passages that best match the question's words
#   3. Merge the two lists with "reciprocal rank fusion": a passage near the
#      top of either list scores well, and one near the top of BOTH scores best.
# The keyword query ORs the words together ("wire | fee | abroad") so a
# passage does not need to contain every word of the question.
_HYBRID_SQL = """
with q as (
    select %s::extensions.vector as v,
           to_tsquery('english', replace(plainto_tsquery('english', %s)::text, ' & ', ' | ')) as tq
),
by_meaning as (
    select c.chunk_id, row_number() over (order by c.embedding operator(extensions.<=>) q.v) as r
    from kb_chunks c, q
    order by c.embedding operator(extensions.<=>) q.v
    limit 20
),
by_keyword as (
    select c.chunk_id, row_number() over (order by ts_rank_cd(c.tsv, q.tq) desc) as r
    from kb_chunks c, q
    where c.tsv @@ q.tq
    order by ts_rank_cd(c.tsv, q.tq) desc
    limit 20
)
select c.doc_id, d.title, c.section, c.content,
       1 - (c.embedding operator(extensions.<=>) q.v) as similarity,
       ts_rank_cd(c.tsv, q.tq) as keyword_rank,
       coalesce(1.0 / (60 + m.r), 0) + coalesce(1.0 / (60 + kw.r), 0) as fused_score
from by_meaning m
full outer join by_keyword kw using (chunk_id)
join kb_chunks c using (chunk_id)
join kb_documents d on d.doc_id = c.doc_id
cross join q
order by fused_score desc
limit %s
"""


def _retrieve_pgvector(question: str, k: int, model: EmbeddingModel) -> Retrieval | None:
    """
    Search the Supabase knowledge base. Returns None if it holds no passages.
    Passages that are not relevant enough (see SEARCH SETTINGS) are dropped.
    Raises an error if the passages were embedded with a different model.
    """
    stored = db._query(
        "select count(*) as total, count(*) filter (where embedding_model = %s) as matching from kb_documents",
        (model.name,),
    )[0]
    if not stored["total"]:
        return None
    if stored["matching"] != stored["total"]:
        raise RuntimeError(
            f"the knowledge base was embedded with another model than {model.name}; run: python db/ingest_docs.py"
        )
    query_vector = to_pgvector(_embed_query(question, model.name))
    rows = db._query(_HYBRID_SQL, (query_vector, question, k * 2))
    passages = [
        Passage(row["doc_id"], row["title"], row["section"], row["content"], round(float(row["similarity"]), 4))
        for row in rows
        if _is_relevant(float(row["similarity"]), float(row["keyword_rank"]), model)
    ]
    return Retrieval(passages[:k], "pgvector")


def _is_relevant(similarity: float, keyword_rank: float, model: EmbeddingModel) -> bool:
    """INPUT: a passage's meaning-similarity and keyword rank, and the model.  OUTPUT: True if it should be used."""
    if similarity >= model.min_similarity:
        return True
    return similarity >= model.min_similarity_with_keywords and keyword_rank >= MIN_KEYWORD_RANK


@lru_cache(maxsize=256)
def _embed_query_cached(question: str, model_name: str) -> tuple[float, ...]:
    # model_name is part of the cache key, so switching models never reuses old numbers.
    return tuple(embed_texts([question], is_query=True)[0])


def _embed_query(question: str, model_name: str) -> list[float]:
    # Repeated questions (e.g. the suggestion buttons) reuse their embedding.
    return list(_embed_query_cached(question.strip(), model_name))


# ---------------------------------------------------------------------------
# BUILT-IN KEYWORD INDEX (offline backup)
# ---------------------------------------------------------------------------
# Common words that say nothing about the topic, so they are ignored.
_STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be been before being below between both but by
    can could did do does doing down during each few for from further had has have having he her here hers him his
    how i if in into is it its just me more most my no nor not now of off on once only or other our out over own
    same she should so some such than that the their them then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would you your yours
    tell please want need know like get much many way ok hi hello thanks thank northstar bank""".split()
)


def _terms(text: str) -> list[str]:
    """Split text into lowercase words, drop filler words, and trim plural "s"."""
    words = re.findall(r"[a-z0-9]+", text.casefold())
    return [w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in words if w not in _STOPWORDS]


class KeywordIndex:
    """
    A small BM25 search index: the classic keyword-scoring formula used by
    search engines. A passage scores higher when it contains the question's
    words often, and when those words are rare across all passages.
    """

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.term_counts = [Counter(_terms(chunk.embedding_text())) for chunk in chunks]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.average_length = sum(self.lengths) / max(len(chunks), 1)
        document_frequency = Counter(term for counts in self.term_counts for term in counts)
        total = len(chunks)
        self.idf = {term: math.log(1 + (total - n + 0.5) / (n + 0.5)) for term, n in document_frequency.items()}

    def search(self, question: str, k: int) -> list[Passage]:
        query_terms = set(_terms(question))
        if not query_terms:
            return []
        scored = []
        for chunk, counts, length in zip(self.chunks, self.term_counts, self.lengths):
            matched = [term for term in query_terms if term in counts]
            if len(matched) / len(query_terms) < MIN_KEYWORD_COVERAGE:
                continue
            score = sum(
                self.idf[term] * counts[term] * 2.2 / (counts[term] + 1.2 * (0.25 + 0.75 * length / self.average_length))
                for term in matched
            )
            if score >= MIN_KEYWORD_SCORE:
                scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [Passage(c.doc_id, c.title, c.section, c.content, round(s, 2)) for s, c in scored[:k]]


@lru_cache(maxsize=1)
def _keyword_index() -> KeywordIndex:
    # Built once, the first time it is needed (reading the PDFs takes a moment).
    return KeywordIndex(load_chunks())


def _retrieve_keyword(question: str, k: int) -> Retrieval:
    return Retrieval(_keyword_index().search(question, k), "keyword")


def knowledge_source() -> str:
    """
    Describe where answers come from, for the web page's sidebar.
    OUTPUT: e.g. "Supabase pgvector (42 passages)" or "built-in keyword index"
    """
    model = embedding_model()
    if db.database_url() and model is not None:
        try:
            row = db._query(
                "select count(*) as n, count(*) filter (where d.embedding_model <> %s) as other_model "
                "from kb_chunks c join kb_documents d using (doc_id)",
                (model.name,),
            )[0]
        except Exception as exc:
            logger.warning("Knowledge base unavailable: %s", exc)
        else:
            if row["n"] and not row["other_model"]:
                return f"Supabase pgvector, {model.name} ({row['n']} passages)"
            if row["other_model"]:
                return f"built-in keyword index (run db/ingest_docs.py for {model.name})"
    return "built-in keyword index"
