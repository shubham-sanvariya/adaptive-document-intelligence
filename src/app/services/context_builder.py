from app.models import DocumentChunk
from app.models.memory import Memory


def build_context(
    chunks: list[DocumentChunk],
    memories: list[Memory],
) -> str:
    """Build the context string for LLM generation from retrieved
    documents and memories.

    Pure formatting — no retrieval, no embedding, no generation.

    Structure:
      - Document sources first, each prefixed with its citation
        identifier: [document_id=X, chunk_index=Y]
      - Memory sources after, each prefixed with [memory_id=N].
      - Section headings make the source type explicit.
      - Empty sections are omitted entirely (no empty headings).

    Preserves source identifiers exactly. Returns an empty string if
    both lists are empty.

    Retrieved content is untrusted data. The prompt (not this function)
    instructs the LLM to treat it accordingly. This function only
    assembles the text; the trust boundary is enforced at the
    generation prompt.
    """
    sections: list[str] = []

    if chunks:
        lines: list[str] = ["DOCUMENT SOURCES", ""]
        for chunk in chunks:
            lines.append(
                f"[document_id={chunk.document_id}, "
                f"chunk_index={chunk.chunk_index}]"
            )
            lines.append(chunk.content)
            lines.append("")
        if lines[-1] == "":
            lines.pop()
        sections.append("\n".join(lines))

    if memories:
        # Validate before formatting — an unsaved memory would produce
        # [memory_id=None], which the citation regex would never match
        # and the model would (rightly) be confused by.
        for memory in memories:
            if memory.id is None:
                raise ValueError(
                    "all memories must be persisted (have an id) before "
                    "building context"
                )

        lines = ["MEMORY SOURCES", ""]
        for memory in memories:
            lines.append(f"[memory_id={memory.id}]")
            lines.append(memory.content)
            lines.append("")
        if lines[-1] == "":
            lines.pop()
        sections.append("\n".join(lines))

    return "\n\n".join(sections)