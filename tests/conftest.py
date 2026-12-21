"""
Shared test settings. pytest loads this file automatically before the tests.
"""

import pytest


@pytest.fixture(autouse=True)
def use_built_in_demo_data(monkeypatch, tmp_path):
    # Remove DATABASE_URL during every test, so tests always use the built-in
    # demo data and the built-in keyword index. They then run offline and
    # give the same result every time.
    monkeypatch.delenv("DATABASE_URL", raising=False)
    # Remove HF_TOKEN, LLM_PROVIDER and EMBEDDING_PROVIDER too, so no test
    # calls the AI or embedding models (neither Hugging Face nor a local Ollama).
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    # Each test gets its own empty ticket file in a temporary folder, so tests
    # never touch data/tickets.db or each other's tickets.
    monkeypatch.setenv("TICKETS_DB_PATH", str(tmp_path / "tickets.db"))
    monkeypatch.setenv("MANAGER_PASSCODE", "test-passcode")
