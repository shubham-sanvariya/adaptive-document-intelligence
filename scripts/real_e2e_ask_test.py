"""
Real end-to-end test for /ask.

Requires:
  - Postgres running (adaptive_postgres container).
  - Ollama running with the configured generation model.
  - FastAPI server running at http://127.0.0.1:8000.

Tests four scenarios:
  1. Question answerable from a document.
  2. Question answerable only from a memory.
  3. Question requiring both.
  4. Question with no relevant sources.

This is NOT a pytest test — it modifies the dev DB and makes real LLM
calls. Run it manually:
    uv run python scripts/real_e2e_ask_test.py

To keep the dev DB clean, it creates a fresh document and memory,
runs the scenarios, then prints results (you can manually clean up
or just use throwaway titles/contents).
"""

import json
import sys
import time

import httpx

from app.db.database import SessionLocal
from app.models.memory import Memory, MemoryType
from app.services.memory_embedding import embed_memory


BASE_URL = "http://127.0.0.1:8000"


def _log(msg: str) -> None:
    print(f"\n{msg}")


def _post(path: str, payload: dict) -> httpx.Response:
    return httpx.post(f"{BASE_URL}{path}", json=payload, timeout=180)


def _ask(question: str, limit: int = 5) -> dict:
    """Call /ask and return the parsed response."""
    response = _post("/ask", {"question": question, "limit": limit})
    if response.status_code != 200:
        raise RuntimeError(
            f"/ask failed: {response.status_code} {response.text}"
        )
    return response.json()


def _print_response(label: str, body: dict) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {label}")
    print(f"{'=' * 70}")
    print(f"Q: {body['question']}")
    print(f"\nA: {body['answer']}")
    print(f"\nDocument sources ({len(body['sources'])}):")
    for s in body["sources"]:
        print(f"  - document_id={s['document_id']}, chunk_index={s['chunk_index']}")
        print(f"    {s['content'][:80]}...")
    print(f"\nMemory sources ({len(body['memories'])}):")
    for m in body["memories"]:
        print(f"  - memory_id={m['memory_id']}, type={m['memory_type']}")
        print(f"    {m['content']}")
    print(f"\nDocument citation validation:")
    print(f"  has_citations: {body['citation_validation']['has_citations']}")
    print(f"  all_valid:     {body['citation_validation']['all_valid']}")
    print(f"  invalid:       {body['citation_validation']['invalid_citations']}")
    print(f"\nMemory citation validation:")
    print(f"  has_citations: {body['memory_citation_validation']['has_citations']}")
    print(f"  all_valid:     {body['memory_citation_validation']['all_valid']}")
    print(f"  invalid:       {body['memory_citation_validation']['invalid_citations']}")


def setup_test_data() -> tuple[int, int]:
    """Create a document + a memory for the scenarios.

    Returns (document_id, memory_id).

    The document is about PostgreSQL. The memory is a user preference
    that doesn't appear in the document.
    """
    # ---- Create the document ----
    doc_response = _post("/documents", {
        "title": "Database Infrastructure Guide",
        "content": (
            "The production application uses PostgreSQL version 16 as "
            "its primary relational database. All persistent state "
            "including user accounts, session data, and document "
            "metadata is stored in this PostgreSQL instance. "
            "The database runs on a dedicated server with 32 GB RAM "
            "and regular automated backups every six hours. "
            "Connection pooling is handled by PgBouncer with a "
            "maximum of 100 concurrent connections."
        ),
        "source": "e2e-test-setup",
    })
    if doc_response.status_code != 201:
        raise RuntimeError(f"Failed to create doc: {doc_response.text}")
    document_id = doc_response.json()["id"]
    print(f"✓ Created document {document_id}")

    # ---- Create a memory directly via the API (no manual DB access) ----
    # We use POST /memories if it exists, otherwise fall back to the
    # direct DB approach. This script assumes POST /memories exists;
    # if not, create via db_session.
    try:
        mem_response = _post("/memories", {
            "content": "The deployment environment is a three-node Kubernetes cluster named 'staging-prod'.",
            "memory_type": "fact",
            "confidence": 0.95,
        })
        if mem_response.status_code == 201:
            memory_id = mem_response.json()["id"]
            print(f"✓ Created memory {memory_id}")
            return document_id, memory_id
    except Exception:
        pass

    # Fallback: create the memory directly via SQLAlchemy.
    # Note: this requires importing the app; assumes running from project root.
    print("⚠ POST /memories not available; using direct DB creation.")
    print("  (Ensure the memory has an embedding — otherwise /ask won't retrieve it.)")


    db = SessionLocal()
    try:
        memory = Memory(
            content="The deployment environment is a three-node Kubernetes cluster named 'staging-prod'.",
            memory_type=MemoryType.FACT,
            confidence=0.95,
            active=True,
        )
        db.add(memory)
        db.commit()
        db.refresh(memory)

        embed_memory(db, memory)
        db.commit()

        memory_id = memory.id
        print(f"✓ Created and embedded memory {memory_id} directly")
        return document_id, memory_id
    finally:
        db.close()


def test_scenario_1_document_only(document_id: int) -> None:
    """A question answerable from the document."""
    _log("SCENARIO 1: Question answerable from a document")

    response = _ask("What database does the application use and what version?")

    _print_response("SCENARIO 1 RESULT", response)

    # Assertions
    answer = response["answer"].lower()
    assert "postgresql" in answer, "Answer should mention PostgreSQL"
    assert "16" in answer, "Answer should mention version 16"

    assert response["citation_validation"]["has_citations"], (
        "Model should cite the document"
    )
    assert response["citation_validation"]["all_valid"], (
        f"All document citations should be valid. "
        f"Invalid: {response['citation_validation']['invalid_citations']}"
    )


def test_scenario_2_memory_only(memory_id: int) -> None:
    """A question answerable only from the memory (not in the document)."""
    _log("SCENARIO 2: Question answerable from a memory")

    response = _ask("What is the name of the Kubernetes cluster?")

    _print_response("SCENARIO 2 RESULT", response)

    answer = response["answer"].lower()
    assert "staging-prod" in answer, (
        "Answer should mention the cluster name 'staging-prod'"
    )

    assert response["memory_citation_validation"]["has_citations"], (
        "Model should cite the memory"
    )
    assert response["memory_citation_validation"]["all_valid"], (
        f"All memory citations should be valid. "
        f"Invalid: {response['memory_citation_validation']['invalid_citations']}"
    )


def test_scenario_3_both_sources(document_id: int, memory_id: int) -> None:
    """A question requiring both the document and the memory."""
    _log("SCENARIO 3: Question requiring both sources")

    response = _ask(
        "How many concurrent connections does the PostgreSQL database "
        "allow, and what is the Kubernetes cluster called?"
    )

    _print_response("SCENARIO 3 RESULT", response)

    answer = response["answer"].lower()
    assert "100" in answer or "pgbouncer" in answer, (
        "Answer should mention connection limit or PgBouncer"
    )
    assert "staging-prod" in answer, (
        "Answer should mention the cluster name"
    )

    # Both citation types should appear.
    assert response["citation_validation"]["has_citations"], (
        "Model should cite the document"
    )
    assert response["memory_citation_validation"]["has_citations"], (
        "Model should cite the memory"
    )
    assert response["citation_validation"]["all_valid"], (
        f"Document citations invalid: "
        f"{response['citation_validation']['invalid_citations']}"
    )
    assert response["memory_citation_validation"]["all_valid"], (
        f"Memory citations invalid: "
        f"{response['memory_citation_validation']['invalid_citations']}"
    )


def test_scenario_4_no_sources() -> None:
    """A question for which neither source has relevant information."""
    _log("SCENARIO 4: Question with no relevant sources")

    response = _ask("What is the capital of France?")

    _print_response("SCENARIO 4 RESULT", response)

    answer = response["answer"].lower()
    # The model should say something about insufficient information.
    insufficient_phrases = [
        "not enough information",
        "insufficient",
        "does not contain",
        "no information",
        "cannot answer",
        "don't have enough",
    ]
    assert any(phrase in answer for phrase in insufficient_phrases), (
        f"Model should indicate insufficient information. Answer: {response['answer']}"
    )

    # The model should NOT cite sources that don't support this claim.
    # Some models might cite irrelevant retrieved sources anyway — this
    # is a known limitation. We check but don't fail on it strictly.
    if response["citation_validation"]["has_citations"]:
        print(
            f"  ⚠ Note: Model cited documents even though they're irrelevant. "
            f"Citations: {response['citation_validation']['valid']}"
        )


def main() -> int:
    print("=" * 70)
    print("  REAL END-TO-END /ask TEST")
    print("=" * 70)

    # Check the server is running.
    try:
        health = httpx.get(f"{BASE_URL}/docs", timeout=5)
        print(f"✓ FastAPI server reachable at {BASE_URL}")
    except Exception as exc:
        print(f"✗ Cannot reach {BASE_URL}: {exc}")
        print("  Start the server first: uv run fastapi dev src/app/main.py")
        return 1

    # Setup.
    document_id, memory_id = setup_test_data()
    print(f"\nTest data created: document_id={document_id}, memory_id={memory_id}")

    # Run scenarios.
    failures = 0
    scenarios = [
        ("Scenario 1 — document only", lambda: test_scenario_1_document_only(document_id)),
        ("Scenario 2 — memory only", lambda: test_scenario_2_memory_only(memory_id)),
        ("Scenario 3 — both sources", lambda: test_scenario_3_both_sources(document_id, memory_id)),
        ("Scenario 4 — no sources", test_scenario_4_no_sources),
    ]

    for label, fn in scenarios:
        try:
            fn()
            print(f"\n✓ {label} PASSED")
        except AssertionError as exc:
            print(f"\n✗ {label} FAILED: {exc}")
            failures += 1
        except Exception as exc:
            print(f"\n✗ {label} ERROR: {type(exc).__name__}: {exc}")
            failures += 1

    # Summary.
    print(f"\n{'=' * 70}")
    if failures == 0:
        print(f"  ✓ All 4 scenarios passed")
    else:
        print(f"  ✗ {failures} of 4 scenarios failed")
    print(f"{'=' * 70}")

    print(f"\nTest data created (for manual cleanup):")
    print(f"  document_id = {document_id}")
    print(f"  memory_id = {memory_id}")

    return 1 if failures > 0 else 0


if __name__ == "__main__":
    sys.exit(main())