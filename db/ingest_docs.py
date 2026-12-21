"""
ingest_docs.py - Loads the bank's help documents into the Supabase knowledge base.

WHAT THIS SCRIPT DOES
---------------------
  1. Connects to the database in DATABASE_URL (from the .env file) and makes
     sure the tables exist (runs db/schema.sql, which also turns on pgvector).
  2. Reads every .md, .txt, and .pdf file in the knowledge/ folder and cuts
     each one into short passages ("chunks"), see supportbot/knowledge.py.
  3. Turns each passage into an embedding with the model chosen by
     EMBEDDING_PROVIDER (nomic-embed-text in Ollama, or bge-small on Hugging
     Face with HF_TOKEN) and stores it in the kb_chunks table.

Switching embedding models re-embeds every document automatically, because
the model's name is stored with each document.

HOW TO RUN IT (from the project folder)
    python db/ingest_docs.py            # only new or changed documents
    python db/ingest_docs.py --rebuild  # re-embed everything

Running it again is safe and cheap: a document whose file has not changed
is skipped, and documents whose files were deleted are removed.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

# Let this script import the "supportbot" package from the project folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import psycopg  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from supportbot.db import CONNECT_TIMEOUT_SECONDS, database_url  # noqa: E402
from supportbot.knowledge import (  # noqa: E402
    KNOWLEDGE_DIR,
    chunk_document,
    embed_texts,
    embedding_model,
    load_documents,
    to_pgvector,
)

SCHEMA_FILE = PROJECT_ROOT / "db" / "schema.sql"


def main() -> None:
    """
    INPUT:  --rebuild flag (optional); DATABASE_URL and EMBEDDING_PROVIDER (or HF_TOKEN) from .env
    OUTPUT: none; prints what was added, updated, skipped, or removed.
    """
    parser = argparse.ArgumentParser(description="Load knowledge/ documents into Supabase pgvector.")
    parser.add_argument("--rebuild", action="store_true", help="re-embed every document, even unchanged ones")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    url = database_url()
    if not url:
        sys.exit("DATABASE_URL is not set. Add it to the .env file first (see README).")
    model = embedding_model()
    if model is None:
        sys.exit("No embedding model. Set EMBEDDING_PROVIDER=ollama (or HF_TOKEN) in .env first (see README).")
    print(f"Embedding model: {model.name} ({model.provider}, {model.dimensions} numbers per passage).")

    documents = load_documents(KNOWLEDGE_DIR)
    print(f"Found {len(documents)} documents in {KNOWLEDGE_DIR.name}/.")

    with psycopg.connect(url, connect_timeout=CONNECT_TIMEOUT_SECONDS) as conn:
        conn.execute(SCHEMA_FILE.read_text(encoding="utf-8"))
        conn.commit()
        print("Tables are ready, pgvector is enabled.")

        # What is already stored: doc_id -> (fingerprint, embedding model).
        stored = {
            doc_id: (content_hash, model)
            for doc_id, content_hash, model in conn.execute(
                "select doc_id, content_hash, embedding_model from kb_documents"
            ).fetchall()
        }

        for document in documents:
            # A "hash" is a short fingerprint of the file's text: if the text
            # changes at all, the fingerprint changes too.
            content_hash = hashlib.sha256(document.text.encode("utf-8")).hexdigest()
            if not args.rebuild and stored.get(document.doc_id) == (content_hash, model.name):
                print(f"  unchanged  {document.source_file}")
                continue

            chunks = chunk_document(document)
            vectors = embed_texts([chunk.embedding_text() for chunk in chunks])

            # Replace the document and its passages in one transaction, so the
            # search never sees a half-loaded document.
            with conn.transaction():
                conn.execute("delete from kb_chunks where doc_id = %s", (document.doc_id,))
                conn.execute(
                    """
                    insert into kb_documents (doc_id, title, source_file, content_hash, embedding_model, chunk_count, updated_at)
                    values (%s, %s, %s, %s, %s, %s, now())
                    on conflict (doc_id) do update set
                        title = excluded.title,
                        source_file = excluded.source_file,
                        content_hash = excluded.content_hash,
                        embedding_model = excluded.embedding_model,
                        chunk_count = excluded.chunk_count,
                        updated_at = now()
                    """,
                    (document.doc_id, document.title, document.source_file, content_hash, model.name, len(chunks)),
                )
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        insert into kb_chunks (chunk_id, doc_id, chunk_index, section, content, embedding)
                        values (%s, %s, %s, %s, %s, %s::extensions.vector)
                        """,
                        [
                            (chunk.chunk_id, chunk.doc_id, index, chunk.section, chunk.content, to_pgvector(vector))
                            for index, (chunk, vector) in enumerate(zip(chunks, vectors))
                        ],
                    )
            action = "updated" if document.doc_id in stored else "added"
            print(f"  {action:<10} {document.source_file} ({len(chunks)} passages)")

        # Remove documents whose files are no longer in the folder.
        current_ids = {document.doc_id for document in documents}
        for doc_id in sorted(set(stored) - current_ids):
            conn.execute("delete from kb_documents where doc_id = %s", (doc_id,))
            print(f"  removed    {doc_id}")

        total = conn.execute("select count(*) from kb_chunks").fetchone()[0]
    print(f"Done. The knowledge base holds {total} passages. Open Supabase -> Table Editor -> kb_chunks to see them.")


if __name__ == "__main__":
    main()
