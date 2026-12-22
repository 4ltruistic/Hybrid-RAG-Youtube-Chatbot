"""Pure LangChain LCEL Hybrid RAG Pipeline (strictly NO LangGraph).

Pipeline stages:
  1. History-aware query condensation (skipped on first turn to save free-tier RPM)
  2. Hybrid RRF retrieval (Chroma dense + BM25 sparse via BaseRetriever)
  3. Grounded prompt formatting with timestamped [S1], [S2], ... citation tags
  4. Google Gemini generation via ChatGoogleGenerativeAI
  5. Safe content extraction & structured source provenance assembly
"""

from __future__ import annotations

import logging
import time
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import Settings
from app.errors import ConfigurationError, ExternalServiceError, RateLimitError
from app.memory import SessionMemoryStore
from app.schemas import ChatResponse, RetrievalMode, SourceChunk

logger = logging.getLogger(__name__)

CONDENSE_SYSTEM_PROMPT = (
    "You rewrite follow-up questions about YouTube video transcripts into standalone "
    "search queries suitable for semantic and keyword retrieval. "
    "Preserve specific technical terms, acronyms, names, and numbers from the user question. "
    "If the question is already standalone, return it unchanged. "
    "Return ONLY the standalone query text with no explanation or quotes."
)

CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", CONDENSE_SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ]
)

ANSWER_SYSTEM_PROMPT = (
    "You are an accurate, concise assistant answering questions about YouTube videos "
    "strictly using the retrieved transcript excerpts below.\n\n"
    "Rules:\n"
    "1. Base every claim ONLY on the provided transcript excerpts. Do not use outside knowledge.\n"
    "2. Cite supporting excerpts inline using bracketed tags such as [S1] or [S2], "
    "and mention the video timestamp when helpful (e.g., [S1, 02:14]).\n"
    "3. If the transcript excerpts do not contain enough information to answer, clearly state "
    "that the answer is not covered in the indexed video transcript(s).\n"
    "4. Organize longer answers with clean bullet points for readability.\n\n"
    "Transcript Excerpts:\n{context}"
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", ANSWER_SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ]
)


def extract_text_content(message_or_value: Any) -> str:
    """Safely extract plain text from Gemini/LangChain outputs (str or list of content blocks)."""
    if isinstance(message_or_value, str):
        return message_or_value.strip()

    content = getattr(message_or_value, "content", message_or_value)
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if text:
                    parts.append(str(text))
        return "\n".join(parts).strip()

    return str(content).strip()


def translate_llm_error(exc: BaseException, model_name: str) -> Exception:
    """Map upstream Gemini exceptions into clean application errors."""
    msg = str(exc)
    lower = msg.lower()
    if any(tok in lower for tok in ("api_key_invalid", "invalid api key", "401", "403", "permission_denied")):
        return ConfigurationError(
            "Google Gemini authentication failed. Check GOOGLE_API_KEY in your .env file "
            "(create a free key at https://aistudio.google.com/apikey)."
        )
    if any(tok in lower for tok in ("429", "resource_exhausted", "quota", "rate limit")):
        return RateLimitError(
            "Google Gemini free-tier rate limit reached (RPM/RPD). Wait briefly and try again."
        )
    return ExternalServiceError(f"Google Gemini error for model '{model_name}': {msg}")


def build_gemini_llm(settings: Settings, *, temperature: float | None = None) -> ChatGoogleGenerativeAI:
    """Instantiate Google Gemini free-tier chat model via langchain-google-genai."""
    api_key = settings.effective_google_api_key
    if not api_key:
        raise ConfigurationError(
            "GOOGLE_API_KEY is not configured. Add a free Gemini API key to your .env file "
            "(https://aistudio.google.com/apikey)."
        )

    eff_temp = settings.default_temperature if temperature is None else temperature
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=api_key,
        temperature=eff_temp,
        max_retries=2,
        timeout=60.0,
    )


def documents_to_sources(documents: list[Document]) -> list[SourceChunk]:
    """Convert retrieved LangChain Documents into structured API SourceChunk items."""
    sources: list[SourceChunk] = []
    for idx, doc in enumerate(documents, start=1):
        meta = doc.metadata
        sources.append(
            SourceChunk(
                citation_id=f"S{idx}",
                chunk_id=str(meta.get("chunk_id", f"chunk_{idx}")),
                video_id=str(meta.get("video_id", "")),
                video_title=str(meta.get("video_title", "Unknown Video")),
                chunk_index=int(meta.get("chunk_index", idx - 1)),
                start_time=float(meta.get("start_time", 0.0)),
                end_time=float(meta.get("end_time", 0.0)),
                start_timestamp=str(meta.get("start_timestamp", "00:00")),
                end_timestamp=str(meta.get("end_timestamp", "00:00")),
                youtube_url=str(meta.get("youtube_url", "")),
                text=doc.page_content,
                rrf_score=float(meta.get("rrf_score", 0.0)),
                dense_rank=meta.get("dense_rank"),
                dense_score=meta.get("dense_score"),
                bm25_rank=meta.get("bm25_rank"),
                bm25_score=meta.get("bm25_score"),
                retrieval_sources=list(meta.get("retrieval_sources", [])),
            )
        )
    return sources


def format_context_for_prompt(documents: list[Document]) -> str:
    """Format retrieved chunks with citation headers and timestamps for grounded prompting."""
    if not documents:
        return "No relevant transcript excerpts were found."

    blocks: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        meta = doc.metadata
        title = meta.get("video_title", "YouTube Video")
        start_ts = meta.get("start_timestamp", "00:00")
        end_ts = meta.get("end_timestamp", "00:00")
        header = f"[S{idx}] Video: \"{title}\" | Timestamp: {start_ts}-{end_ts}"
        blocks.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def run_hybrid_rag_chain(
    *,
    question: str,
    session_id: str,
    retriever: BaseRetriever,
    llm: BaseChatModel,
    model_name: str,
    retrieval_mode: RetrievalMode,
    memory_store: SessionMemoryStore,
) -> ChatResponse:
    """Execute the pure LangChain LCEL Hybrid RAG pipeline end-to-end."""
    start_perf = time.perf_counter()
    chat_history: list[BaseMessage] = memory_store.get_history(session_id)

    # Stage 1: Condense follow-up question via LCEL (only when history exists)
    rewritten_query: str | None = None
    search_query = question.strip()
    if chat_history:
        condense_chain = CONDENSE_PROMPT | llm | RunnableLambda(extract_text_content) | StrOutputParser()
        try:
            candidate = condense_chain.invoke(
                {"chat_history": chat_history, "question": search_query}
            ).strip()
            if candidate:
                search_query = candidate
                if candidate.lower() != question.strip().lower():
                    rewritten_query = candidate
        except (ConfigurationError, RateLimitError, ExternalServiceError):
            raise
        except Exception as exc:
            translated = translate_llm_error(exc, model_name)
            if isinstance(translated, (ConfigurationError, RateLimitError)):
                raise translated from exc
            logger.warning("Query condensation failed, using original question: %s", exc)

    # Stage 2: Hybrid RRF retrieval via custom LangChain BaseRetriever
    docs: list[Document] = retriever.invoke(search_query)

    # Short-circuit if nothing was retrieved (saves Gemini quota & prevents hallucination)
    if not docs:
        answer = (
            "I could not find any relevant excerpts in the currently indexed YouTube transcript(s) "
            "to answer your question."
        )
        memory_store.append_turn(session_id, question, answer)
        elapsed_ms = round((time.perf_counter() - start_perf) * 1000, 2)
        return ChatResponse(
            answer=answer,
            session_id=session_id,
            question=question,
            rewritten_query=rewritten_query,
            retrieval_mode=retrieval_mode,
            model_used=model_name,
            sources=[],
            latency_ms=elapsed_ms,
        )

    # Stage 3 & 4: Format context -> grounded prompt -> Gemini generation (pure LCEL)
    context_text = format_context_for_prompt(docs)
    generation_chain = ANSWER_PROMPT | llm | RunnableLambda(extract_text_content)
    try:
        answer = generation_chain.invoke(
            {
                "context": context_text,
                "chat_history": chat_history,
                "question": question,
            }
        )
    except (ConfigurationError, RateLimitError, ExternalServiceError):
        raise
    except Exception as exc:
        raise translate_llm_error(exc, model_name) from exc

    if not answer:
        answer = "The model returned an empty response. Please try rephrasing your question."

    # Stage 5: Persist chat turn & return structured provenance
    memory_store.append_turn(session_id, question, answer)
    sources = documents_to_sources(docs)
    elapsed_ms = round((time.perf_counter() - start_perf) * 1000, 2)

    return ChatResponse(
        answer=answer,
        session_id=session_id,
        question=question,
        rewritten_query=rewritten_query,
        retrieval_mode=retrieval_mode,
        model_used=model_name,
        sources=sources,
        latency_ms=elapsed_ms,
    )
