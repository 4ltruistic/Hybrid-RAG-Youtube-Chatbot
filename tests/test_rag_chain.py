"""Tests for pure LangChain LCEL RAG pipeline and strict NO-LangGraph guarantee."""

from __future__ import annotations

import sys

from langchain_core.messages import AIMessage

from app.memory import SessionMemoryStore
from app.rag_chain import extract_text_content, run_hybrid_rag_chain
from app.retrieval import HybridIndexStore
from app.youtube import TranscriptSnippet, chunk_transcript_snippets
from tests.conftest import RecordingFakeChatModel


def test_no_langgraph_imported_in_app() -> None:
    # Ensure our application modules never import langgraph
    import app.config  # noqa: F401
    import app.embeddings  # noqa: F401
    import app.main  # noqa: F401
    import app.memory  # noqa: F401
    import app.rag_chain  # noqa: F401
    import app.retrieval  # noqa: F401
    import app.service  # noqa: F401
    import app.youtube  # noqa: F401

    assert not any(
        mod_name == "langgraph" or mod_name.startswith("langgraph.")
        for mod_name in sys.modules
        if mod_name.startswith("langgraph")
    )


def test_extract_text_content_handles_str_and_blocks() -> None:
    assert extract_text_content("  hello  ") == "hello"
    assert extract_text_content(AIMessage(content="from ai")) == "from ai"
    block_msg = AIMessage(content=[{"type": "text", "text": "Part 1"}, {"type": "text", "text": "Part 2"}])
    assert extract_text_content(block_msg) == "Part 1\nPart 2"


def test_lcel_rag_chain_skips_condense_on_first_turn_and_rewrites_on_followup(
    index_store: HybridIndexStore,
) -> None:
    docs = chunk_transcript_snippets(
        [
            TranscriptSnippet("BM25 excels at exact keyword and acronym matching.", 0.0, 12.0),
            TranscriptSnippet("Dense embeddings capture semantic meaning across paraphrases.", 12.0, 12.0),
        ],
        video_id="dQw4w9WgXcQ",
        video_title="Hybrid RAG 101",
    )
    index_store.add_video_documents("dQw4w9WgXcQ", docs)

    fake_llm = RecordingFakeChatModel(
        responses=[
            "BM25 excels at exact keywords [S1, 00:00].",
            "How do dense embeddings compare to BM25?",
            "Dense embeddings handle semantic paraphrases [S1, 00:12].",
        ],
        calls=[],
    )
    memory = SessionMemoryStore(max_messages=10)
    retriever = index_store.build_retriever(mode="hybrid", top_k=2)

    # Turn 1: no history -> 1 LLM call (no wasted condensation call)
    res1 = run_hybrid_rag_chain(
        question="What is BM25 good at?",
        session_id="s1",
        retriever=retriever,
        llm=fake_llm,
        model_name="gemini-2.5-flash",
        retrieval_mode="hybrid",
        memory_store=memory,
    )
    assert res1.rewritten_query is None
    assert len(fake_llm.calls) == 1
    assert len(res1.sources) >= 1
    assert res1.sources[0].citation_id == "S1"

    # Turn 2: history present -> condensation + answer (2 more LLM calls)
    res2 = run_hybrid_rag_chain(
        question="What about dense embeddings?",
        session_id="s1",
        retriever=retriever,
        llm=fake_llm,
        model_name="gemini-2.5-flash",
        retrieval_mode="hybrid",
        memory_store=memory,
    )
    assert res2.rewritten_query == "How do dense embeddings compare to BM25?"
    assert len(fake_llm.calls) == 3
    assert len(memory.get_history("s1")) == 4
