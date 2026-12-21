"""
run_eval.py - Measures how well the chatbot finds answers and spots sensitive issues.

WHAT THIS SCRIPT DOES
---------------------
Runs every question in eval/golden_set.jsonl (questions with known correct
outcomes) and reports three scores:

  Retrieval hit rate : for questions the documents answer, how often the
                       right document is among the passages found.
  No-answer accuracy : for off-topic questions, how often the bot correctly
                       finds nothing (instead of answering with unrelated text).
  Escalation         : precision = of the requests escalated, how many should
                       have been; recall = of the requests that should be
                       escalated, how many were (missing one is the worse error).

It uses the same search as the app: Supabase pgvector when DATABASE_URL and
an embedding model (EMBEDDING_PROVIDER, see knowledge.py) are set, otherwise
the built-in keyword index. Only the keyword
rules are used to spot sensitive issues, so no AI credit is spent.

HOW TO RUN IT (from the project folder)
    python eval/run_eval.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

from supportbot.knowledge import retrieve  # noqa: E402
from supportbot.safety import detect_sensitive  # noqa: E402

GOLDEN_SET = Path(__file__).resolve().parent / "golden_set.jsonl"


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    cases = [json.loads(line) for line in GOLDEN_SET.read_text(encoding="utf-8").splitlines() if line.strip()]

    hits = answers = no_answer_ok = no_answers = 0
    true_escalations = false_escalations = missed_escalations = 0
    backend = "?"
    for case in cases:
        question, expect = case["question"], case["expect"]
        category = detect_sensitive(question)
        if expect == "escalate":
            ok = category == case["category"]
            true_escalations += category is not None
            missed_escalations += category is None
            print(f"{'ok  ' if ok else 'FAIL'} escalate  {str(category):20} {question}")
            continue
        if category is not None:
            false_escalations += 1
            print(f"FAIL escalated {category:20} {question}")
            continue
        result = retrieve(question)
        backend = result.backend
        found = [p.doc_id for p in result.passages]
        if expect == "answer":
            answers += 1
            ok = case["doc"] in found
            hits += ok
            top = f"{result.passages[0].score:.2f}" if result.passages else "-"
            print(f"{'ok  ' if ok else 'FAIL'} answer    top={top:6} {question}  -> {found[:2]}")
        else:
            no_answers += 1
            ok = not found
            no_answer_ok += ok
            print(f"{'ok  ' if ok else 'FAIL'} no answer {'' if ok else str(found[:2]):20} {question}")

    escalated = true_escalations + false_escalations
    should_escalate = true_escalations + missed_escalations
    print()
    print(f"Search backend:     {backend}")
    print(f"Retrieval hit rate: {hits}/{answers} ({hits / max(answers, 1):.0%})")
    print(f"No-answer accuracy: {no_answer_ok}/{no_answers} ({no_answer_ok / max(no_answers, 1):.0%})")
    print(f"Escalation precision: {true_escalations}/{escalated} ({true_escalations / max(escalated, 1):.0%})")
    print(f"Escalation recall:    {true_escalations}/{should_escalate} ({true_escalations / max(should_escalate, 1):.0%})")


if __name__ == "__main__":
    main()
