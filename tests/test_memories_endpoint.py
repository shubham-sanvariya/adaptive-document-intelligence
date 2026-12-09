"""
Endpoint tests for the memory inspection APIs:
  - GET /memories
  - GET /memories/{id}
  - GET /memories/{id}/history
"""


import pytest

from app.models import Document
from app.models.memory import Memory, MemoryType
from app.services.memory_inspection import get_memory_history
from app.services.memory_persistence import create_memory, supersede_memory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_memory(
    db_session,
    *,
    content: str = "A memory.",
    memory_type: MemoryType = MemoryType.FACT,
    user_id: int | None = None,
    source_document_id: int | None = None,
    source_chunk_index: int | None = None,
    confidence: float | None = 0.9,
) -> Memory:
    m = create_memory(
        db_session,
        content=content,
        memory_type=memory_type,
        confidence=confidence,
        user_id=user_id,
        source_document_id=source_document_id,
        source_chunk_index=source_chunk_index,
    )
    db_session.commit()
    return m


def _make_document(db_session, title: str = "Doc") -> Document:
    doc = Document(title=title, content="doc content")
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)
    return doc


# ===========================================================================
# GET /memories — list endpoint
# ===========================================================================

def test_list_memories_empty(client):
    response = client.get("/memories")
    assert response.status_code == 200
    body = response.json()
    assert body["memories"] == []
    assert body["returned"] == 0
    assert body["skip"] == 0
    assert body["limit"] == 20


def test_list_memories_returns_active_only(client, db_session):
    active = _make_memory(db_session, content="Active.")
    inactive = _make_memory(db_session, content="Inactive.")
    inactive.active = False
    db_session.commit()

    response = client.get("/memories")
    assert response.status_code == 200
    ids = {m["id"] for m in response.json()["memories"]}
    assert active.id in ids
    assert inactive.id not in ids


def test_list_memories_filter_by_memory_type(client, db_session):
    fact = _make_memory(db_session, content="Fact.", memory_type=MemoryType.FACT)
    pref = _make_memory(db_session, content="Pref.", memory_type=MemoryType.PREFERENCE)

    response = client.get("/memories?memory_type=fact")
    ids = {m["id"] for m in response.json()["memories"]}
    assert fact.id in ids
    assert pref.id not in ids


def test_list_memories_filter_by_user_id(client, db_session):
    null_user = _make_memory(db_session, content="Null user.", user_id=None)
    user5 = _make_memory(db_session, content="User 5.", user_id=5)

    # Default user_id=None → NULL scope only.
    null_ids = {m["id"] for m in client.get("/memories").json()["memories"]}
    assert null_user.id in null_ids
    assert user5.id not in null_ids

    # Explicit user_id=5.
    user5_ids = {m["id"] for m in client.get("/memories?user_id=5").json()["memories"]}
    assert user5.id in user5_ids
    assert null_user.id not in user5_ids


def test_list_memories_pagination(client, db_session):
    for i in range(5):
        _make_memory(db_session, content=f"M{i}.")

    page1 = client.get("/memories?limit=2&skip=0").json()
    page2 = client.get("/memories?limit=2&skip=2").json()

    assert page1["returned"] == 2
    assert page2["returned"] == 2
    assert page1["skip"] == 0
    assert page2["skip"] == 2
    assert {m["id"] for m in page1["memories"]}.isdisjoint(
        {m["id"] for m in page2["memories"]}
    )


def test_list_memories_skip_beyond_total_returns_empty(client, db_session):
    _make_memory(db_session, content="Only one.")

    response = client.get("/memories?skip=100")
    body = response.json()
    assert body["memories"] == []
    assert body["returned"] == 0


def test_list_memories_invalid_limit_rejected(client):
    assert client.get("/memories?limit=0").status_code == 422
    assert client.get("/memories?limit=101").status_code == 422


def test_list_memories_invalid_skip_rejected(client):
    assert client.get("/memories?skip=-1").status_code == 422


def test_list_memories_ordered_newest_first(client, db_session):
    older = _make_memory(db_session, content="Older.")
    newer = _make_memory(db_session, content="Newer.")

    response = client.get("/memories")
    ordered_ids = [m["id"] for m in response.json()["memories"]]
    # Newest first (higher id, since created_at may tie in tests).
    assert ordered_ids == [newer.id, older.id]


# ===========================================================================
# GET /memories/{id} — detail endpoint
# ===========================================================================

def test_get_memory_by_id(client, db_session):
    m = _make_memory(db_session, content="Test memory.")

    response = client.get(f"/memories/{m.id}")
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == m.id
    assert body["content"] == "Test memory."
    assert body["memory_type"] == "fact"
    assert body["active"] is True
    assert body["superseded_by"] is None


def test_get_memory_missing_returns_404(client):
    response = client.get("/memories/999999")
    assert response.status_code == 404


def test_get_inactive_memory_returns_it(client, db_session):
    """Detail endpoint returns inactive memories (unlike list)."""
    m = _make_memory(db_session, content="Inactive.")
    m.active = False
    db_session.commit()

    response = client.get(f"/memories/{m.id}")
    assert response.status_code == 200
    assert response.json()["active"] is False


def test_get_memory_includes_source_document(client, db_session):
    doc = _make_document(db_session, title="Source Doc")
    m = _make_memory(
        db_session,
        content="With source.",
        source_document_id=doc.id,
        source_chunk_index=2,
    )

    response = client.get(f"/memories/{m.id}")
    assert response.status_code == 200
    body = response.json()
    assert body["source_document_id"] == doc.id
    assert body["source_chunk_index"] == 2
    assert body["source_document"] is not None
    assert body["source_document"]["id"] == doc.id
    assert body["source_document"]["title"] == "Source Doc"


def test_get_memory_with_null_source(client, db_session):
    m = _make_memory(
        db_session,
        content="No source.",
        memory_type=MemoryType.PREFERENCE,
    )

    response = client.get(f"/memories/{m.id}")
    body = response.json()
    assert body["source_document"] is None
    assert body["source_document_id"] is None
    assert body["source_chunk_index"] is None


def test_get_memory_includes_supersession_links(client, db_session):
    """Detail endpoint exposes superseded_by_memory and supersedes."""
    old = _make_memory(db_session, content="Old version.")
    new = _make_memory(db_session, content="New version.")
    supersede_memory(db_session, old_memory_id=old.id, new_memory_id=new.id)
    db_session.commit()

    # Inspect the old (superseded) memory.
    old_response = client.get(f"/memories/{old.id}")
    old_body = old_response.json()
    assert old_body["active"] is False
    assert old_body["superseded_by"] == new.id
    assert old_body["superseded_by_memory"] is not None
    assert old_body["superseded_by_memory"]["id"] == new.id
    assert old_body["superseded_by_memory"]["content"] == "New version."
    assert old_body["supersedes"] == []  # old never superseded anything

    # Inspect the new (active) memory.
    new_response = client.get(f"/memories/{new.id}")
    new_body = new_response.json()
    assert new_body["active"] is True
    assert new_body["superseded_by"] is None
    assert new_body["superseded_by_memory"] is None
    assert len(new_body["supersedes"]) == 1
    assert new_body["supersedes"][0]["id"] == old.id


# ===========================================================================
# GET /memories/{id}/history — history endpoint
# ===========================================================================

def test_get_memory_history_no_supersession(client, db_session):
    """A memory with no supersession history has a single-element chain."""
    m = _make_memory(db_session, content="Standalone.")

    response = client.get(f"/memories/{m.id}/history")
    assert response.status_code == 200
    body = response.json()
    assert body["memory_id"] == m.id
    assert len(body["chain"]) == 1
    assert body["chain"][0]["id"] == m.id
    assert body["current"]["id"] == m.id
    assert body["truncated"] is False


def test_get_memory_history_linear_chain(client, db_session):
    """A → B → C: history shows all three, current is C."""
    a = _make_memory(db_session, content="A.")
    b = _make_memory(db_session, content="B.")
    c = _make_memory(db_session, content="C.")
    supersede_memory(db_session, old_memory_id=a.id, new_memory_id=b.id)
    supersede_memory(db_session, old_memory_id=b.id, new_memory_id=c.id)
    db_session.commit()

    # Query from the middle (b).
    response = client.get(f"/memories/{b.id}/history")
    assert response.status_code == 200
    body = response.json()
    assert [m["id"] for m in body["chain"]] == [a.id, b.id, c.id]
    assert body["current"]["id"] == c.id
    assert body["truncated"] is False


def test_get_memory_history_from_inactive_memory(client, db_session):
    """Querying history from an inactive memory returns the full chain."""
    a = _make_memory(db_session, content="A.")
    b = _make_memory(db_session, content="B.")
    supersede_memory(db_session, old_memory_id=a.id, new_memory_id=b.id)
    db_session.commit()

    response = client.get(f"/memories/{a.id}/history")
    body = response.json()
    assert [m["id"] for m in body["chain"]] == [a.id, b.id]
    assert body["current"]["id"] == b.id


def test_get_memory_history_from_active_tip(client, db_session):
    """Querying from the active tip returns the full chain."""
    a = _make_memory(db_session, content="A.")
    b = _make_memory(db_session, content="B.")
    supersede_memory(db_session, old_memory_id=a.id, new_memory_id=b.id)
    db_session.commit()

    response = client.get(f"/memories/{b.id}/history")
    body = response.json()
    assert [m["id"] for m in body["chain"]] == [a.id, b.id]
    assert body["current"]["id"] == b.id


def test_get_memory_history_consolidation(client, db_session):
    """C supersedes both A and B. History of C shows all three
    chronologically."""
    a = _make_memory(db_session, content="Version A.")
    b = _make_memory(db_session, content="Version B.")
    c = _make_memory(db_session, content="Consolidated C.")

    supersede_memory(db_session, old_memory_id=a.id, new_memory_id=c.id)
    supersede_memory(db_session, old_memory_id=b.id, new_memory_id=c.id)
    db_session.commit()

    response = client.get(f"/memories/{c.id}/history")
    body = response.json()

    chain_ids = [m["id"] for m in body["chain"]]
    assert set(chain_ids) == {a.id, b.id, c.id}
    # C is the tip (last chronologically).
    assert chain_ids.index(c.id) == len(chain_ids) - 1
    assert body["current"]["id"] == c.id
    assert body["truncated"] is False


def test_get_memory_history_missing_returns_404(client):
    response = client.get("/memories/999999/history")
    assert response.status_code == 404


def test_get_memory_history_truncation_flag(db_session):
    """Directly test the service: with a small max_depth, a long chain
    reports truncated=True."""
    memories = [_make_memory(db_session, content=f"M{i}.") for i in range(5)]
    for i in range(4):
        supersede_memory(
            db_session,
            old_memory_id=memories[i].id,
            new_memory_id=memories[i + 1].id,
        )
    db_session.commit()

    # Direct service call with max_depth=2 (well below the chain length).
    chain, truncated = get_memory_history(db_session, memories[-1], max_depth=2)

    assert truncated is True
    assert len(chain) < 5


# ===========================================================================
# Cross-endpoint consistency
# ===========================================================================

def test_list_and_detail_agree(client, db_session):
    """A memory in the list response should match the detail response
    for the same id (for fields both expose)."""
    m = _make_memory(
        db_session,
        content="Consistent.",
        source_document_id=None,
        confidence=0.85,
    )

    list_body = client.get("/memories").json()
    listed = next(mem for mem in list_body["memories"] if mem["id"] == m.id)

    detail_body = client.get(f"/memories/{m.id}").json()

    # Fields present in both responses must agree.
    for field in ["id", "content", "memory_type", "confidence", "active",
                  "superseded_by", "source_document_id",
                  "source_chunk_index", "user_id", "created_at", "updated_at"]:
        assert listed[field] == detail_body[field], f"Mismatch in field {field}"

# ===========================================================================
# max_depth validation
# ===========================================================================

def test_get_memory_history_invalid_max_depth_rejected(db_session):
    """max_depth must be a positive integer."""
    m = _make_memory(db_session, content="Test.")

    for bad in [0, -1, True, False, 1.5, "10"]:
        with pytest.raises(ValueError, match="max_depth"):
            get_memory_history(db_session, m, max_depth=bad)


# ===========================================================================
# Cycle handling
# ===========================================================================

def test_get_memory_history_detects_cycle(db_session, caplog):
    """Create a real cycle (C → A) and verify the walk detects it."""
    import logging

    a = _make_memory(db_session, content="A.")
    b = _make_memory(db_session, content="B.")
    c = _make_memory(db_session, content="C.")

    supersede_memory(db_session, old_memory_id=a.id, new_memory_id=b.id)
    supersede_memory(db_session, old_memory_id=b.id, new_memory_id=c.id)
    db_session.commit()

    # Create a genuine cycle: C.superseded_by = A (was None).
    # Now A → B → C → A → ...
    c.superseded_by = a.id
    db_session.flush()

    # Query from B (in the cycle) to traverse it.
    with caplog.at_level(logging.WARNING, logger="app.services.memory_inspection"):
        chain, truncated = get_memory_history(db_session, b, max_depth=50)

    assert truncated is True
    assert any("cycle" in r.message.lower() for r in caplog.records)


def test_select_current_memory_multiple_tips(db_session):
    """Directly test the multiple-tips fallback in select_current_memory.

    This state is unreachable through get_memory_history (the walk
    builds a connected chain with at most one tip) but the selector
    handles it defensively.
    """
    from app.services.memory_inspection import select_current_memory

    m1 = _make_memory(db_session, content="M1.")
    m2 = _make_memory(db_session, content="M2.")
    # Both have superseded_by = None (freshly created).
    chain = [m1, m2]

    current, used_fallback = select_current_memory(chain)

    assert used_fallback is True
    assert current.id == m2.id   # later id wins


def test_select_current_memory_zero_tips(db_session):
    """Directly test the zero-tips fallback (cycle case)."""
    from app.services.memory_inspection import select_current_memory

    m1 = _make_memory(db_session, content="M1.")
    m2 = _make_memory(db_session, content="M2.")
    # Fabricate a chain where both have successors (cycle-like).
    m1.superseded_by = m2.id
    m2.superseded_by = m1.id
    chain = [m1, m2]

    current, used_fallback = select_current_memory(chain)

    assert used_fallback is True
    assert current.id == m2.id   # later id wins