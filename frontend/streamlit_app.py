"""Streamlit frontend for the Hybrid Retrieval RAG YouTube Chatbot.

Communicates exclusively with the FastAPI backend over HTTP.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import requests
import streamlit as st

DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


def api_request(
    method: str,
    base_url: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    timeout: float = 90.0,
) -> tuple[bool, Any]:
    """Send an HTTP request to the FastAPI backend and return (ok, payload_or_error_str)."""
    url = f"{base_url.rstrip('/')}{path}"
    try:
        resp = requests.request(method, url, json=json_body, timeout=timeout)
    except requests.ConnectionError:
        return (
            False,
            f"Cannot connect to FastAPI backend at `{base_url}`. "
            "Start it with `uvicorn app.main:app --reload`.",
        )
    except requests.Timeout:
        return False, "Request timed out waiting for the backend."
    except requests.RequestException as exc:
        return False, f"Network error: {exc}"

    try:
        data = resp.json()
    except ValueError:
        data = {"error": resp.text or f"HTTP {resp.status_code}"}

    if 200 <= resp.status_code < 300:
        return True, data

    error_msg = data.get("error") or data.get("detail") or f"HTTP {resp.status_code}"
    return False, str(error_msg)


def init_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"yt-{uuid.uuid4().hex[:8]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "selected_video_ids" not in st.session_state:
        st.session_state.selected_video_ids = []


def render_source_cards(sources: list[dict[str, Any]]) -> None:
    """Render retrieved chunk provenance cards with RRF, dense, and BM25 diagnostics."""
    if not sources:
        st.caption("No transcript chunks were retrieved for this query.")
        return

    for src in sources:
        channels = " + ".join(ch.upper() for ch in src.get("retrieval_sources", [])) or "N/A"
        dense_part = (
            f"Dense #{src['dense_rank']} ({src['dense_score']:.3f})"
            if src.get("dense_rank") is not None and src.get("dense_score") is not None
            else "Dense —"
        )
        bm25_part = (
            f"BM25 #{src['bm25_rank']} ({src['bm25_score']:.3f})"
            if src.get("bm25_rank") is not None and src.get("bm25_score") is not None
            else "BM25 —"
        )
        rrf_score = src.get("rrf_score", 0.0)
        ts_range = f"{src.get('start_timestamp', '00:00')}–{src.get('end_timestamp', '00:00')}"
        yt_url = src.get("youtube_url", "")

        with st.container(border=True):
            header_col, link_col = st.columns([4, 1])
            with header_col:
                st.markdown(
                    f"**[{src['citation_id']}] {src.get('video_title', 'YouTube Video')}**  "
                    f"· `{ts_range}` · `{channels}`"
                )
            with link_col:
                if yt_url:
                    st.link_button("Watch", yt_url, width="stretch")

            st.caption(f"RRF: `{rrf_score:.5f}`  |  {dense_part}  |  {bm25_part}")
            st.write(src.get("text", ""))


def render_citation_pills(sources: list[dict[str, Any]]) -> None:
    """Show compact clickable timestamp links right under an assistant answer."""
    if not sources:
        return
    parts: list[str] = []
    for src in sources:
        label = f"{src['citation_id']} · {src['start_timestamp']}"
        url = src.get("youtube_url", "")
        parts.append(f"[{label}]({url})" if url else f"`{label}`")
    st.caption("Sources: " + " &nbsp;|&nbsp; ".join(parts))


def main() -> None:
    st.set_page_config(
        page_title="Hybrid RAG YouTube Chatbot",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.title("🎬 YouTube Hybrid RAG")
        st.caption("Pure LangChain LCEL · Chroma + BM25 + RRF · Gemini")

        backend_url = st.text_input(
            "FastAPI Backend URL",
            value=DEFAULT_BACKEND_URL,
            help="URL where the FastAPI backend is running.",
        ).rstrip("/")

        ok_health, health = api_request("GET", backend_url, "/api/v1/health", timeout=5.0)
        if ok_health:
            st.success(
                f"Backend Online · {health['indexed_videos']} video(s) · "
                f"{health['total_chunks']} chunks"
            )
            key_c1, key_c2 = st.columns(2)
            key_c1.metric("HF Emb", "Ready" if health["hf_token_configured"] else "Missing")
            key_c2.metric("Gemini", "Ready" if health["google_api_key_configured"] else "Missing")
            st.caption(
                f"Embed: `{health['embedding_model']}`  \n"
                f"LLM: `{health['gemini_model']}`"
            )
        else:
            st.error(health)
            health = None

        st.divider()

        # Ingest Video Form
        st.subheader("1. Index a YouTube Video")
        with st.form("ingest_form", clear_on_submit=True):
            yt_url = st.text_input(
                "YouTube URL or Video ID",
                placeholder="https://www.youtube.com/watch?v=...",
            )
            lang_raw = st.text_input(
                "Preferred Languages (comma-separated)",
                value="en, en-US, en-GB",
            )
            force_reindex = st.checkbox("Force re-index if already indexed", value=False)
            submitted = st.form_submit_button("Index Video", type="primary", width="stretch")

        if submitted:
            if not yt_url.strip():
                st.warning("Paste a YouTube URL or 11-character video ID first.")
            else:
                languages = [lang.strip() for lang in lang_raw.split(",") if lang.strip()] or ["en"]
                with st.spinner("Fetching transcript, chunking with timestamps & indexing..."):
                    ok_ing, ing_data = api_request(
                        "POST",
                        backend_url,
                        "/api/v1/videos/ingest",
                        json_body={
                            "url": yt_url.strip(),
                            "languages": languages,
                            "force_reindex": force_reindex,
                        },
                        timeout=120.0,
                    )
                if ok_ing:
                    if ing_data.get("already_indexed"):
                        st.info(ing_data["message"])
                    else:
                        st.success(ing_data["message"])
                    st.rerun()
                else:
                    st.error(ing_data)

        st.divider()

        # Indexed Videos Library
        st.subheader("2. Indexed Videos")
        indexed_videos: list[dict[str, Any]] = []
        if ok_health:
            ok_vids, vids_data = api_request("GET", backend_url, "/api/v1/videos", timeout=10.0)
            if ok_vids:
                indexed_videos = vids_data.get("videos", [])

        active_ids = {v["video_id"] for v in indexed_videos}
        st.session_state.selected_video_ids = [
            vid for vid in st.session_state.selected_video_ids if vid in active_ids
        ]

        if not indexed_videos:
            st.caption("No videos indexed yet. Add a YouTube URL above.")
        else:
            st.caption("Select videos to scope search (leave unchecked to search all).")
            new_selection: list[str] = []
            for vid_info in indexed_videos:
                vid = vid_info["video_id"]
                with st.container(border=True):
                    top_l, top_r = st.columns([4, 1])
                    with top_l:
                        checked = st.checkbox(
                            vid_info["title"],
                            value=vid in st.session_state.selected_video_ids,
                            key=f"sel_{vid}",
                        )
                        if checked:
                            new_selection.append(vid)
                    with top_r:
                        if st.button("🗑️", key=f"del_{vid}", help="Delete video"):
                            ok_del, del_res = api_request(
                                "DELETE", backend_url, f"/api/v1/videos/{vid}", timeout=20.0
                            )
                            if ok_del:
                                st.success(del_res["message"])
                                st.rerun()
                            else:
                                st.error(del_res)
                    cap_type = "Auto" if vid_info.get("is_generated_transcript") else "Manual"
                    st.caption(
                        f"`{vid_info['duration_formatted']}` · "
                        f"{vid_info['chunk_count']} chunks · "
                        f"{vid_info['language_code']} ({cap_type})"
                    )
            st.session_state.selected_video_ids = new_selection

        st.divider()

        # Hybrid Retrieval Controls
        with st.expander("3. Hybrid Retrieval Settings", expanded=False):
            retrieval_mode = st.selectbox(
                "Retrieval Mode",
                options=["hybrid", "dense", "sparse"],
                index=0,
                help="hybrid = Chroma Dense + BM25 Sparse fused with Reciprocal Rank Fusion.",
            )
            top_k = st.slider("Top-K Chunks", min_value=1, max_value=15, value=5)
            dense_weight = st.slider("Dense (Vector) Weight", 0.0, 1.0, 0.6, 0.05)
            bm25_weight = st.slider("BM25 (Keyword) Weight", 0.0, 1.0, 0.4, 0.05)
            rrf_k = st.slider("RRF Constant (k)", min_value=10, max_value=120, value=60, step=5)
            temperature = st.slider("Gemini Temperature", 0.0, 1.0, 0.2, 0.05)

            if retrieval_mode == "hybrid" and dense_weight == 0.0 and bm25_weight == 0.0:
                st.warning("At least one weight must be > 0 in hybrid mode.")

        # Session Controls
        with st.expander("4. Chat Session", expanded=False):
            st.caption(f"Session ID: `{st.session_state.session_id}`")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("New Session", width="stretch"):
                    st.session_state.session_id = f"yt-{uuid.uuid4().hex[:8]}"
                    st.session_state.messages = []
                    st.rerun()
            with c2:
                if st.button("Clear History", width="stretch"):
                    api_request(
                        "DELETE",
                        backend_url,
                        f"/api/v1/sessions/{st.session_state.session_id}",
                        timeout=10.0,
                    )
                    st.session_state.messages = []
                    st.rerun()

    # ── Main Area ────────────────────────────────────────────────────────────
    st.title("Hybrid Retrieval RAG YouTube Chatbot")
    scope_label = (
        f"Scoped to {len(st.session_state.selected_video_ids)} selected video(s)"
        if st.session_state.selected_video_ids
        else f"Searching all {len(indexed_videos)} indexed video(s)"
    )
    st.caption(
        f"Mode: **{retrieval_mode.upper()}** · Top-K: **{top_k}** · "
        f"Weights: Dense **{dense_weight:.2f}** / BM25 **{bm25_weight:.2f}** · {scope_label}"
    )

    chat_tab, compare_tab = st.tabs(["💬 Chat with Videos", "🔬 Compare Retrievers (No LLM Cost)"])

    # ── Tab 1: Conversational Hybrid RAG ─────────────────────────────────────
    with chat_tab:
        if not st.session_state.messages:
            st.info(
                "Index one or more YouTube videos in the sidebar, then ask questions below. "
                "Answers are grounded in transcript excerpts with clickable timestamp citations."
            )

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    render_citation_pills(msg["sources"])
                    with st.expander("🔍 Hybrid Retrieval Details"):
                        meta_parts = [
                            f"Mode: `{msg.get('retrieval_mode', 'hybrid')}`",
                            f"Model: `{msg.get('model_used', 'gemini')}`",
                            f"Latency: `{msg.get('latency_ms', 0):.0f} ms`",
                        ]
                        st.caption("  |  ".join(meta_parts))
                        if msg.get("rewritten_query"):
                            st.info(f"Rewritten follow-up query: **{msg['rewritten_query']}**")
                        render_source_cards(msg["sources"])

        prompt = st.chat_input(
            "Ask a question about the indexed YouTube video(s)...",
            disabled=not ok_health,
        )
        if prompt:
            if not indexed_videos:
                st.warning("Please index at least one YouTube video first.")
            elif retrieval_mode == "hybrid" and dense_weight == 0.0 and bm25_weight == 0.0:
                st.warning("Set at least one of Dense Weight or BM25 Weight above 0.")
            else:
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Retrieving hybrid context & generating answer with Gemini..."):
                        ok_chat, chat_data = api_request(
                            "POST",
                            backend_url,
                            "/api/v1/chat",
                            json_body={
                                "question": prompt,
                                "session_id": st.session_state.session_id,
                                "video_ids": st.session_state.selected_video_ids or None,
                                "top_k": top_k,
                                "mode": retrieval_mode,
                                "dense_weight": dense_weight,
                                "bm25_weight": bm25_weight,
                                "rrf_k": rrf_k,
                                "temperature": temperature,
                            },
                            timeout=120.0,
                        )
                    if ok_chat:
                        answer = chat_data["answer"]
                        st.markdown(answer)
                        render_citation_pills(chat_data.get("sources", []))
                        with st.expander("🔍 Hybrid Retrieval Details"):
                            st.caption(
                                f"Mode: `{chat_data['retrieval_mode']}`  |  "
                                f"Model: `{chat_data['model_used']}`  |  "
                                f"Latency: `{chat_data['latency_ms']:.0f} ms`"
                            )
                            if chat_data.get("rewritten_query"):
                                st.info(
                                    f"Rewritten follow-up query: **{chat_data['rewritten_query']}**"
                                )
                            render_source_cards(chat_data.get("sources", []))

                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sources": chat_data.get("sources", []),
                                "rewritten_query": chat_data.get("rewritten_query"),
                                "retrieval_mode": chat_data.get("retrieval_mode"),
                                "model_used": chat_data.get("model_used"),
                                "latency_ms": chat_data.get("latency_ms"),
                            }
                        )
                    else:
                        st.error(chat_data)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": f"⚠️ Error: {chat_data}", "sources": []}
                        )

    # ── Tab 2: Side-by-Side Retriever Comparison ─────────────────────────────
    with compare_tab:
        st.subheader("Compare Hybrid RRF vs Dense Vector vs BM25 Keyword")
        st.caption(
            "Calls `/api/v1/retrieve` directly without calling Gemini — ideal for tuning "
            "weights and demonstrating why Hybrid RRF outperforms single-stage retrieval."
        )
        cmp_query = st.text_input(
            "Test Search Query",
            placeholder="e.g., exact acronym, speaker quote, or conceptual question",
        )
        if st.button("Run Side-by-Side Retrieval", type="primary", disabled=not ok_health):
            if not cmp_query.strip():
                st.warning("Enter a search query first.")
            elif not indexed_videos:
                st.warning("Index at least one YouTube video first.")
            else:
                col_h, col_d, col_s = st.columns(3)
                for col, mode_name, title in [
                    (col_h, "hybrid", "Hybrid (RRF)"),
                    (col_d, "dense", "Dense (Chroma + HF)"),
                    (col_s, "sparse", "Sparse (BM25)"),
                ]:
                    with col:
                        st.markdown(f"#### {title}")
                        eff_dw = 0.6 if (mode_name == "hybrid" and dense_weight == 0 and bm25_weight == 0) else dense_weight
                        eff_bw = 0.4 if (mode_name == "hybrid" and dense_weight == 0 and bm25_weight == 0) else bm25_weight
                        ok_r, r_data = api_request(
                            "POST",
                            backend_url,
                            "/api/v1/retrieve",
                            json_body={
                                "query": cmp_query.strip(),
                                "video_ids": st.session_state.selected_video_ids or None,
                                "top_k": top_k,
                                "mode": mode_name,
                                "dense_weight": eff_dw,
                                "bm25_weight": eff_bw,
                                "rrf_k": rrf_k,
                            },
                            timeout=60.0,
                        )
                        if ok_r:
                            st.caption(f"Latency: `{r_data['latency_ms']:.1f} ms`")
                            render_source_cards(r_data.get("sources", []))
                        else:
                            st.error(r_data)


if __name__ == "__main__":
    main()
