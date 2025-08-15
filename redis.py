import os
import io
import time
import json
import math
import uuid
import shutil
import tempfile
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

import numpy as np
import streamlit as st


HF_CACHE_DIR = os.path.join(os.getcwd(), ".hf_cache")
os.environ["HF_HOME"] = HF_CACHE_DIR
os.environ["TRANSFORMERS_CACHE"] = HF_CACHE_DIR
os.makedirs(HF_CACHE_DIR, exist_ok=True)

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from faster_whisper import WhisperModel
from pydub import AudioSegment


APP_TITLE = "🎧 Audio-to-Text RAG for Podcast Search"
PERSIST_DIR = "./podrag_db"
os.makedirs(PERSIST_DIR, exist_ok=True)

COLLECTION_NAME = "podcast_chunks"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"  
DEFAULT_WHISPER_MODEL = "base"  


@dataclass
class PodcastChunk:
    id: str
    episode: str
    start_time: float
    end_time: float
    text: str
    embedding: np.ndarray


@st.cache_resource(show_spinner=True)
def load_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL):
    return SentenceTransformer(model_name)

@st.cache_resource(show_spinner=True)
def load_whisper(model_size: str = DEFAULT_WHISPER_MODEL):
    return WhisperModel(model_size)

def chunk_transcript(transcript: str, max_chars: int = 500, stride: int = 50) -> List[str]:
    chunks = []
    start = 0
    while start < len(transcript):
        end = min(start + max_chars, len(transcript))
        chunks.append(transcript[start:end])
        start += max_chars - stride
    return chunks

def embed_chunks(embedder, chunks: List[str]) -> List[np.ndarray]:
    return embedder.encode(chunks, convert_to_numpy=True)


st.set_page_config(APP_TITLE, layout="wide")
st.title(APP_TITLE)


uploaded_files = st.file_uploader("Upload Podcast Episodes (mp3/wav/m4a)", type=["mp3","wav","m4a"], accept_multiple_files=True)

if uploaded_files:
    whisper_model = load_whisper()
    embedder = load_embedder()

    st.info("Processing episodes...")
    chroma_client = chromadb.Client(Settings(persist_directory=PERSIST_DIR))
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

    for file in uploaded_files:
        st.subheader(f"Processing {file.name}")
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(file.read())
            tmp_path = tmp.name

        segments, _ = whisper_model.transcribe(tmp_path, beam_size=5, word_timestamps=True)

        for segment in segments:
            text_chunks = chunk_transcript(segment.text)
            embeddings = embed_chunks(embedder, text_chunks)
            for i, chunk_text in enumerate(text_chunks):
                chunk_id = str(uuid.uuid4())
                collection.add(
                    documents=[chunk_text],
                    metadatas=[{
                        "episode": file.name,
                        "start_time": segment.start,
                        "end_time": segment.end
                    }],
                    ids=[chunk_id],
                    embeddings=[embeddings[i]]
                )
        os.remove(tmp_path)
    st.success("Episodes processed and indexed!")

# Query section
query_text = st.text_input("Search query across episodes:")
if query_text and uploaded_files:
    embedder = load_embedder()
    chroma_client = chromadb.Client(Settings(persist_directory=PERSIST_DIR))
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
    query_embedding = embedder.encode([query_text], convert_to_numpy=True)
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=5
    )
    st.subheader("Top results:")
    for doc, meta in zip(results['documents'][0], results['metadatas'][0]):
        st.markdown(f"**Episode:** {meta['episode']}  \n**Start:** {meta['start_time']}s  **End:** {meta['end_time']}s  \n{doc}")

st.info("Done! You can now search multiple episodes efficiently.")



def hhmmss(seconds: float) -> str:
    seconds = max(0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"

@dataclass
class Chunk:
    episode_id: str
    episode_title: str
    text: str
    start: float
    end: float
    segment_idx: int  


@st.cache_resource(show_spinner=False)
def load_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL):
    return SentenceTransformer(model_name)

@st.cache_resource(show_spinner=False)
def load_whisper(model_size: str = DEFAULT_WHISPER_MODEL, compute_type: str = "auto"):
   
    return WhisperModel(model_size, device="auto", compute_type=compute_type)


@st.cache_resource(show_spinner=False)
def get_chroma_client():
    os.makedirs(PERSIST_DIR, exist_ok=True)
    client = chromadb.Client(Settings(persist_directory=PERSIST_DIR))
    return client

@st.cache_resource(show_spinner=False)
def get_or_create_collection():
    client = get_chroma_client()
    try:
        col = client.get_collection(COLLECTION_NAME)
    except Exception:
        col = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    return col


def transcribe_audio_to_words(model: WhisperModel, wav_path: str, language: str = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Transcribe audio and return (segments, words) with timestamps.

    segments: list of {id, start, end, text}
    words:    list of {start, end, word}
    """
    segments = []
    words = []


    transcription, info = model.transcribe(wav_path, word_timestamps=True, language=language)

    for i, seg in enumerate(transcription):
        segments.append({
            "id": i,
            "start": float(seg.start),
            "end": float(seg.end),
            "text": seg.text.strip(),
        })
        if seg.words is not None:
            for w in seg.words:
                words.append({
                    "start": float(w.start),
                    "end": float(w.end),
                    "word": w.word,
                    "segment_id": i,
                })
    return segments, words


def build_temporal_chunks(episode_id: str,
                          episode_title: str,
                          words: List[Dict[str, Any]],
                          segments: List[Dict[str, Any]],
                          max_seconds: float = 28.0,
                          max_chars: int = 480,
                          stride_seconds: float = 6.0) -> List[Chunk]:
    """Greedy temporal chunking over word stream with overlap (stride).
    Produces timestamped chunks aligned to Whisper segment ids.
    """
    if not words:
        return []
    chunks: List[Chunk] = []

    i = 0
    n = len(words)
    while i < n:
        start_time = words[i]["start"]
        end_time = start_time
        text_tokens = []
        last_segment = words[i]["segment_id"]
        j = i
        while j < n:
            w = words[j]
            candidate = (" ".join(text_tokens) + (" " if text_tokens else "") + w["word"]).strip()
            end_time = w["end"]
            if (end_time - start_time) > max_seconds or len(candidate) > max_chars:
                break
            text_tokens.append(w["word"])
            last_segment = w["segment_id"]
            j += 1

        chunk_text = " ".join(text_tokens).strip()
        if chunk_text:
            chunks.append(Chunk(
                episode_id=episode_id,
                episode_title=episode_title,
                text=chunk_text,
                start=float(start_time),
                end=float(end_time),
                segment_idx=int(last_segment),
            ))

        target_time = start_time + stride_seconds
        while i < n and words[i]["start"] < target_time:
            i += 1
        if i >= n and j > i:
            i = j 

    return chunks


def audio_bytes_to_wav(tmpdir: str, file_bytes: bytes, orig_name: str) -> str:
    """Convert uploaded audio bytes to WAV with ffmpeg via pydub."""
    base, ext = os.path.splitext(orig_name)
    in_path = os.path.join(tmpdir, f"src{ext}")
    with open(in_path, "wb") as f:
        f.write(file_bytes)
    audio = AudioSegment.from_file(in_path)
    wav_path = os.path.join(tmpdir, f"{base}.wav")
    audio.export(wav_path, format="wav")
    return wav_path


def index_episode(file_bytes: bytes,
                  display_name: str,
                  embedder: SentenceTransformer,
                  whisper: WhisperModel,
                  language: str = None,
                  max_seconds: float = 28.0,
                  max_chars: int = 480,
                  stride_seconds: float = 6.0) -> Dict[str, Any]:
    """Transcribe + chunk + upsert into Chroma. Returns summary dict."""
    col = get_or_create_collection()


    with tempfile.TemporaryDirectory() as tmp:
        wav_path = audio_bytes_to_wav(tmp, file_bytes, display_name)
        segments, words = transcribe_audio_to_words(whisper, wav_path, language=language)
        episode_id = str(uuid.uuid4())

        chunks = build_temporal_chunks(episode_id, display_name, words, segments,
                                       max_seconds=max_seconds, max_chars=max_chars, stride_seconds=stride_seconds)
        if not chunks:
            return {"ok": False, "message": "No chunks produced (empty transcript?)"}

        texts = [c.text for c in chunks]
        metadatas = [{
            "episode_id": c.episode_id,
            "episode_title": c.episode_title,
            "start": c.start,
            "end": c.end,
            "segment_idx": c.segment_idx,
        } for c in chunks]
        ids = [f"{c.episode_id}:{k}:{int(c.start*1000)}" for k, c in enumerate(chunks)]


        embeddings = embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True).tolist()

  
        col.add(documents=texts, metadatas=metadatas, ids=ids, embeddings=embeddings)

    return {
        "ok": True,
        "episode_id": episode_id,
        "num_segments": len(segments),
        "num_words": len(words),
        "num_chunks": len(metadatas),
        "title": display_name,
    }



def retrieve(query: str, k: int = 6) -> Dict[str, Any]:
    col = get_or_create_collection()
    results = col.query(query_texts=[query], n_results=k, include=["distances", "metadatas", "documents"])

    out = []
    for doc, meta, dist in zip(results.get("documents", [[]])[0],
                               results.get("metadatas", [[]])[0],
                               results.get("distances", [[]])[0]):
        sim = 1.0 - float(dist)
        out.append({
            "text": doc,
            "similarity": sim,
            "episode_title": meta.get("episode_title"),
            "episode_id": meta.get("episode_id"),
            "start": meta.get("start"),
            "end": meta.get("end"),
            "segment_idx": meta.get("segment_idx"),
        })
    return {"results": out}


def synthesize_answer(query: str, hits: List[Dict[str, Any]]) -> str:
    """If OPENAI_API_KEY present, ask an LLM to summarize the retrieved evidence.
    Otherwise, return a concise extractive synthesis.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:

        lines = ["Answer (extractive):"]
        for i, h in enumerate(hits, 1):
            ts = f"{hhmmss(h['start'])}–{hhmmss(h['end'])}"
            lines.append(f"{i}. [{h['episode_title']}] @ {ts}: {h['text']}")
        lines.append("\nTip: set OPENAI_API_KEY to enable abstractive synthesis.")
        return "\n".join(lines)

    try:

        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        context = "\n\n".join([
            f"Episode: {h['episode_title']} | Time {hhmmss(h['start'])}-{hhmmss(h['end'])}\n{h['text']}"
            for h in hits
        ])
        prompt = (
            "You are a helpful analyst for podcast transcripts. Given a user query and a set of \n"
            "timestamped transcript snippets from multiple episodes, produce a concise answer \n"
            "grounded in the snippets. Cite episode title and timecodes in-line like [Title @ mm:ss].\n"
            "If something is unclear, state the limitation.\n\n"
            f"User query: {query}\n\nContext:\n{context}\n\nConcise answer:" )

        chat = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a precise assistant for timestamped RAG over podcasts."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return chat.choices[0].message.content.strip()
    except Exception as e:
        return f"LLM synthesis failed, showing extracts instead. Error: {e}"


def sidebar_controls():
    st.sidebar.header("Index Settings")
    with st.sidebar.expander("Transcription (Whisper)", expanded=True):
        whisper_size = st.selectbox("Model size", ["tiny", "base", "small" , "medium" , "large-v3"], index=1)
        compute_type = st.selectbox("Compute type", ["auto", "float16", "int8_float16", "int8"], index=0)
        language = st.text_input("Force language (optional)", value="")
    with st.sidebar.expander("Chunking", expanded=True):
        max_seconds = st.slider("Max seconds per chunk", 10, 60, 28)
        max_chars = st.slider("Max characters per chunk", 200, 1000, 480, step=20)
        stride_seconds = st.slider("Stride (overlap) seconds", 2, 20, 6)
    with st.sidebar.expander("Retrieval", expanded=True):
        k = st.slider("Top K results", 2, 15, 6)
    with st.sidebar.expander("Answering", expanded=True):
        use_llm = st.toggle("Use OpenAI for synthesis (if key set)", value=True)
    return {
        "whisper_size": whisper_size,
        "compute_type": compute_type,
        "language": language.strip() or None,
        "max_seconds": float(max_seconds),
        "max_chars": int(max_chars),
        "stride_seconds": float(stride_seconds),
        "k": int(k),
        "use_llm": bool(use_llm),
    }


def render_result_card(hit: Dict[str, Any]):
    with st.container(border=True):
        ts = f"{hhmmss(hit['start'])}–{hhmmss(hit['end'])}"
        st.markdown(f"**{hit['episode_title']}**  ")
        st.caption(f"{ts}  |  similarity: {hit['similarity']:.3f}")
        st.write(hit["text"])


def export_readme_button():
    content = f"""# {APP_TITLE}

This is a single-file Streamlit app for Audio-to-Text Retrieval-Augmented Generation (RAG) over podcast episodes.

## Features
- Upload & transcribe multiple episodes with Whisper (faster-whisper)
- Timestamp-aware chunking and local Chroma vector search
- Topic queries across episodes with timecode references
- Optional OpenAI synthesis for concise answers

## Run locally
```bash
pip install -U streamlit faster-whisper sentence-transformers chromadb pydub numpy
streamlit run audio_rag_podcast_app.py
```

## Deploy on Hugging Face Spaces
- Create a Space (Streamlit)
- Add `audio_rag_podcast_app.py` and a `requirements.txt`:
```
streamlit
faster-whisper
sentence-transformers
chromadb
pydub
numpy
```
- (Optional) Add an `OPENAI_API_KEY` secret for synthesis.

## Notes
- Index persists in `./podrag_db`. Delete it to rebuild from scratch.
- All chunk metadata includes episode title, segment index, and start/end times.
"""
    st.download_button("⬇️ Export README.md", content, file_name="README.md", mime="text/markdown")


def export_jsonl_button():
    col = get_or_create_collection()
   
   
    try:
       
        q = col.query(query_texts=[""], n_results=5000, include=["documents", "metadatas", "ids"])
        docs = q.get("documents", [[]])[0]
        metas = q.get("metadatas", [[]])[0]
        ids = q.get("ids", [[]])[0]
    except Exception:
        docs, metas, ids = [], [], []

    lines = []
    for d, m, i in zip(docs, metas, ids):
        rec = {"id": i, "text": d, **(m or {})}
        lines.append(json.dumps(rec, ensure_ascii=False))

    b = "\n".join(lines).encode("utf-8")
    st.download_button("⬇️ Export index.jsonl", b, file_name="index.jsonl", mime="application/json")



def main():
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)
    st.caption("Upload episodes → Transcribe → Index → Query across episodes with timestamps")

    cfg = sidebar_controls()

 
    with st.spinner("Loading embedding model…"):
        embedder = load_embedder(DEFAULT_EMBEDDING_MODEL)
    with st.spinner("Loading Whisper…"):
        whisper = load_whisper(cfg["whisper_size"], cfg["compute_type"]) 

  
    st.subheader("1) Upload & Index Episodes")
    uploaded = st.file_uploader("Upload audio files (mp3/wav/m4a)", accept_multiple_files=True, type=["mp3", "wav", "m4a", "aac", "flac", "ogg"])

    c1, c2, c3 = st.columns([1,1,2])
    with c1:
        reset = st.button("🗑️ Clear Index (delete ./podrag_db)")
    with c2:
        do_index = st.button("🔎 Transcribe & Index")
    with c3:
        export_readme_button()
        export_jsonl_button()

    if reset:
        if os.path.isdir(PERSIST_DIR):
            shutil.rmtree(PERSIST_DIR)
       
        get_chroma_client.clear()
        get_or_create_collection.clear()
        st.success("Index cleared. You can re-index fresh uploads.")

    if do_index and uploaded:
        progress = st.progress(0.0, text="Indexing…")
        total = len(uploaded)
        for idx, up in enumerate(uploaded, 1):
            try:
                with st.spinner(f"Transcribing {up.name} …"):
                    summary = index_episode(
                        file_bytes=up.getvalue(),
                        display_name=up.name,
                        embedder=embedder,
                        whisper=whisper,
                        language=cfg["language"],
                        max_seconds=cfg["max_seconds"],
                        max_chars=cfg["max_chars"],
                        stride_seconds=cfg["stride_seconds"],
                    )
                if summary.get("ok"):
                    st.success(f"Indexed: {summary['title']} — chunks: {summary['num_chunks']}")
                else:
                    st.warning(f"{up.name}: {summary.get('message','Unknown issue')}")
            except Exception as e:
                st.error(f"Failed on {up.name}: {e}")
            progress.progress(idx/total, text=f"Indexed {idx}/{total}")

    st.divider()

    
    st.subheader("2) Search & Ask Questions")
    q = st.text_input("Ask about a topic across episodes (e.g., 'What did they say about transformers vs RNNs?')")
    k = cfg["k"]

    if st.button("🔍 Search") and q.strip():
        t0 = time.time()
        retrieved = retrieve(q, k=k)
        hits = retrieved["results"]
        t_retrieval = time.time() - t0

        if not hits:
            st.info("No results. Try re-indexing or a broader query.")
        else:
 
            with st.spinner("Preparing answer…"):
                if cfg["use_llm"]:
                    answer = synthesize_answer(q, hits)
                else:
                    answer = synthesize_answer(q, hits=hits[:k])  # extractive

            st.markdown("### 🧠 Answer")
            st.write(answer)
            st.caption(f"Retrieval latency: {t_retrieval*1000:.0f} ms | TopK: {k}")

            st.markdown("### 🎯 Top Matches")
            for h in hits:
                render_result_card(h)

    st.markdown("\n\n")
    with st.expander("ℹ️ How it works"):
        st.markdown(
            """
            **Pipeline**
            1. **Transcribe** with faster-whisper → segments + word timestamps
            2. **Chunk** by time/length with overlap (stride) to preserve context
            3. **Embed** chunks via `all-MiniLM-L6-v2`
            4. **Index** vectors in Chroma with timestamps, episode, segment ids
            5. **Retrieve** top-K chunks for your query
            6. **Synthesize** (optional LLM) or show extractive evidence with timecodes

            **Why chunk with timestamps?**
            - So we can point you to **exact moments** in episodes where a topic occurred.
            - Overlap helps catch references that straddle chunk boundaries.

            **Extensibility**
            - Swap the embedder or DB (Pinecone/Weaviate) by changing a few lines.
            - Add rerankers (e.g., bge-reranker) to improve precision-at-K.
            - Plug in diarization (pyannote) and include speaker metadata.
            """
        )

    st.caption("Built for coursework & demos — single-file simplicity, production-friendly patterns.")


if __name__ == "__main__":
    main()
