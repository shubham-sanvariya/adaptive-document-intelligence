import pytest

from app.services.chunking import chunk_text


# ---------------------------------------------------------------------------
# Empty / whitespace-only
# ---------------------------------------------------------------------------

def test_empty_input_returns_empty_list():
    assert chunk_text("") == []


def test_whitespace_only_input_returns_empty_list():
    assert chunk_text("   \n\t  ") == []


# ---------------------------------------------------------------------------
# Short / boundary inputs
# ---------------------------------------------------------------------------

def test_text_shorter_than_chunk_size_returns_one_chunk():
    text = "hello"
    result = chunk_text(text, chunk_size=10, overlap=2)
    assert result == ["hello"]


def test_text_exactly_chunk_size_returns_one_chunk():
    text = "abcdefghij"  # length 10
    result = chunk_text(text, chunk_size=10, overlap=2)
    assert result == ["abcdefghij"]


def test_text_one_longer_than_chunk_size_returns_two_chunks():
    text = "abcdefghijk"  # length 11
    result = chunk_text(text, chunk_size=10, overlap=2)
    assert len(result) == 2
    # second chunk starts at 10 - 2 = 8
    assert result[0] == "abcdefghij"
    assert result[1] == "ijk"       # slice from index 8: "ij" + "k"


# ---------------------------------------------------------------------------
# Overlap behavior
# ---------------------------------------------------------------------------

def test_overlap_shares_expected_characters():
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    result = chunk_text(text, chunk_size=10, overlap=3)

    assert result == [
        "ABCDEFGHIJ",
        "HIJKLMNOPQ",
        "OPQRSTUVWX",
        "VWXYZ",
    ]


def test_consecutive_chunks_share_overlap_characters():
    text = "abcdefghijklmnop"
    chunk_size, overlap = 8, 3
    result = chunk_text(text, chunk_size=chunk_size, overlap=overlap)

    for prev, curr in zip(result, result[1:]):
        shared = prev[-overlap:]
        assert curr.startswith(shared), (
            f"expected '{curr}' to start with '{shared}'"
        )


def test_preserves_original_text_without_overlap():
    # Concatenating chunks while skipping overlapping tail should reconstruct text
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    chunk_size, overlap = 10, 3
    result = chunk_text(text, chunk_size=chunk_size, overlap=overlap)

    reconstructed = result[0]
    for chunk in result[1:]:
        reconstructed += chunk[overlap:]
    assert reconstructed == text


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------

def test_zero_chunk_size_raises():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0)


def test_negative_chunk_size_raises():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=-5)


def test_negative_overlap_raises():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, overlap=-1)


def test_overlap_equal_to_chunk_size_raises():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, overlap=10)


def test_overlap_greater_than_chunk_size_raises():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, overlap=15)


# ---------------------------------------------------------------------------
# Unicode
# ---------------------------------------------------------------------------

def test_unicode_text_preserved():
    text = "héllo wörld — こんにちは — 🌍"
    result = chunk_text(text, chunk_size=100, overlap=10)
    assert result == [text]


def test_unicode_text_chunked_preserves_characters():
    text = "αβγδεζηθικλμνξοπρστυφχψω"  # 24 Greek chars
    result = chunk_text(text, chunk_size=10, overlap=3)
    reconstructed = result[0]
    for chunk in result[1:]:
        reconstructed += chunk[3:]
    assert reconstructed == text


def test_unicode_multibyte_emoji_not_split_incorrectly():
    # Python slices by code point, so emojis are preserved as whole characters
    text = "a" * 5 + "🌍" * 5 + "b" * 5
    result = chunk_text(text, chunk_size=8, overlap=2)
    # Every chunk should be a valid string; reconstruct and compare
    reconstructed = result[0]
    for chunk in result[1:]:
        reconstructed += chunk[2:]
    assert reconstructed == text