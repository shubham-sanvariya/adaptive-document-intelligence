
from app.models import DocumentChunk
from app.services.claim_ingestion import compute_extraction_hash


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chunk(content: str = "Employees get 20 days.") -> DocumentChunk:
    """Bare DocumentChunk — not attached to a session, enough for hashing."""
    return DocumentChunk(
        document_id=1,
        chunk_index=0,
        content=content,
        embedding=None,
    )


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_identical_inputs_same_hash():
    chunk = _chunk()
    h1 = compute_extraction_hash(chunk, model="m", prompt_version="v1")
    h2 = compute_extraction_hash(chunk, model="m", prompt_version="v1")
    assert h1 == h2


def test_hash_is_hex_64_chars():
    h = compute_extraction_hash(_chunk(), model="m", prompt_version="v1")
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


# ---------------------------------------------------------------------------
# Content changes
# ---------------------------------------------------------------------------

def test_different_content_different_hash():
    a = _chunk("Alpha.")
    b = _chunk("Beta.")
    assert (
        compute_extraction_hash(a, model="m", prompt_version="v1")
        != compute_extraction_hash(b, model="m", prompt_version="v1")
    )


def test_leading_whitespace_change_different_hash():
    a = _chunk("Employees get 20 days.")
    b = _chunk("  Employees get 20 days.")
    assert (
        compute_extraction_hash(a, model="m", prompt_version="v1")
        != compute_extraction_hash(b, model="m", prompt_version="v1")
    )


def test_trailing_whitespace_change_different_hash():
    a = _chunk("Employees get 20 days.")
    b = _chunk("Employees get 20 days.  ")
    assert (
        compute_extraction_hash(a, model="m", prompt_version="v1")
        != compute_extraction_hash(b, model="m", prompt_version="v1")
    )


def test_internal_whitespace_change_different_hash():
    a = _chunk("Employees  get 20 days.")     # two spaces
    b = _chunk("Employees get 20 days.")      # one space
    assert (
        compute_extraction_hash(a, model="m", prompt_version="v1")
        != compute_extraction_hash(b, model="m", prompt_version="v1")
    )


def test_newline_vs_space_different_hash():
    a = _chunk("Line one. Line two.")
    b = _chunk("Line one.\nLine two.")
    assert (
        compute_extraction_hash(a, model="m", prompt_version="v1")
        != compute_extraction_hash(b, model="m", prompt_version="v1")
    )


# ---------------------------------------------------------------------------
# Model changes
# ---------------------------------------------------------------------------

def test_different_model_different_hash():
    chunk = _chunk()
    assert (
        compute_extraction_hash(chunk, model="gemma4:latest-64k", prompt_version="v1")
        != compute_extraction_hash(chunk, model="llama3.2:70b", prompt_version="v1")
    )


def test_same_model_prefix_different_suffix_different_hash():
    # Defensive: don't truncate the model name.
    chunk = _chunk()
    assert (
        compute_extraction_hash(chunk, model="model-a", prompt_version="v1")
        != compute_extraction_hash(chunk, model="model-b", prompt_version="v1")
    )


# ---------------------------------------------------------------------------
# Prompt-version changes
# ---------------------------------------------------------------------------

def test_different_prompt_version_different_hash():
    chunk = _chunk()
    assert (
        compute_extraction_hash(chunk, model="m", prompt_version="v1")
        != compute_extraction_hash(chunk, model="m", prompt_version="v2")
    )


# ---------------------------------------------------------------------------
# Unicode
# ---------------------------------------------------------------------------

def test_unicode_content_deterministic():
    chunk = _chunk("Café — naïve — 日本語 — 🌍")
    h1 = compute_extraction_hash(chunk, model="m", prompt_version="v1")
    h2 = compute_extraction_hash(chunk, model="m", prompt_version="v1")
    assert h1 == h2


def test_unicode_content_different_from_ascii_equivalent():
    # Different Unicode content → different hash.
    a = _chunk("café")
    b = _chunk("cafe")
    assert (
        compute_extraction_hash(a, model="m", prompt_version="v1")
        != compute_extraction_hash(b, model="m", prompt_version="v1")
    )


def test_unicode_normalization_not_applied():
    # "é" (U+00E9, single codepoint) vs "e" + combining acute (U+0065 U+0301).
    # These look identical but are different byte sequences.
    # The hash should treat them as different (we don't normalize).
    precomposed = _chunk("caf\u00e9")                    # café
    decomposed = _chunk("cafe\u0301")                    # café with combining accent
    assert precomposed.content != decomposed.content
    assert (
        compute_extraction_hash(precomposed, model="m", prompt_version="v1")
        != compute_extraction_hash(decomposed, model="m", prompt_version="v1")
    )


# ---------------------------------------------------------------------------
# Empty content
# ---------------------------------------------------------------------------

def test_empty_content_deterministic():
    chunk = _chunk("")
    h1 = compute_extraction_hash(chunk, model="m", prompt_version="v1")
    h2 = compute_extraction_hash(chunk, model="m", prompt_version="v1")
    assert h1 == h2


def test_empty_content_different_from_whitespace_content():
    empty = _chunk("")
    spaces = _chunk("   ")
    assert (
        compute_extraction_hash(empty, model="m", prompt_version="v1")
        != compute_extraction_hash(spaces, model="m", prompt_version="v1")
    )


# ---------------------------------------------------------------------------
# Irrelevant fields excluded
# ---------------------------------------------------------------------------

def test_document_id_not_hashed():
    a = _chunk("Same.")
    a.document_id = 1
    b = _chunk("Same.")
    b.document_id = 999

    assert (
        compute_extraction_hash(a, model="m", prompt_version="v1")
        == compute_extraction_hash(b, model="m", prompt_version="v1")
    )


def test_chunk_index_not_hashed():
    a = _chunk("Same.")
    a.chunk_index = 0
    b = _chunk("Same.")
    b.chunk_index = 42

    assert (
        compute_extraction_hash(a, model="m", prompt_version="v1")
        == compute_extraction_hash(b, model="m", prompt_version="v1")
    )


# ---------------------------------------------------------------------------
# Ambiguous boundary defense
# ---------------------------------------------------------------------------

def test_ambiguous_boundary_does_not_collide():
    # With naive concatenation, ("ab", "c", "d") and ("a", "bc", "d")
    # would produce the same string. JSON's structural delimiters prevent this.
    a = _chunk("ab")
    h_a = compute_extraction_hash(a, model="c", prompt_version="d")

    b = _chunk("a")
    h_b = compute_extraction_hash(b, model="bc", prompt_version="d")

    assert h_a != h_b