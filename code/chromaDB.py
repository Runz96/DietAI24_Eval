# --- Chroma: open-or-build from CSV ---
import os
import math
import hashlib
import pandas as pd
import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set")

EMBED_MODEL = "text-embedding-3-large"

def _stable_id(food_code: str, desc: str) -> str:
    """Deterministic ID to avoid dupes across runs: f{code}:{sha1(desc)}"""
    h = hashlib.sha1(desc.encode("utf-8")).hexdigest()[:16]
    return f"f{food_code}:{h}"

def _embed_batch(client: OpenAI, texts: list[str]) -> list[list[float]]:
    r = client.embeddings.create(model=EMBED_MODEL, input=texts)
    # OpenAI may return data out of order; sort by index to be safe
    return [d.embedding for d in sorted(r.data, key=lambda x: x.index)]

def open_or_build_chroma_from_csv(
    csv_path: str,
    persist_dir: str,
    collection_name: str = "fndds",
    *,
    rebuild: bool = False,
    batch_size: int = 512,
):
    """
    If the collection exists with data, reuse it. Otherwise build from CSV.
    Set rebuild=True to drop & recreate.
    """
    client = chromadb.PersistentClient(path=persist_dir)

    # Try to get or create the collection
    existing_names = {c.name for c in client.list_collections()}
    if collection_name in existing_names:
        col = client.get_collection(collection_name)
        if rebuild:
            client.delete_collection(collection_name)
            col = client.create_collection(collection_name)
        else:
            # If it already has vectors, just reuse
            try:
                n = col.count()  # available in recent Chroma versions
            except Exception:
                # Fallback: peek to infer non-empty
                peek = col.peek(limit=1) if hasattr(col, "peek") else {"ids": []}
                n = len(peek.get("ids", []))
            if n and n > 0:
                print(f"[Chroma] Reusing existing collection '{collection_name}' with {n} items at {persist_dir}")
                return col
            # else: empty collection -> we will ingest
    else:
        col = client.create_collection(collection_name)

    print(f"[Chroma] Building collection '{collection_name}' from CSV...")

    # Load and sanitize CSV
    df = pd.read_csv(csv_path, dtype=str)
    required = {"Food code", "Food description"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {', '.join(sorted(missing))}")
    df = df[list(required)].dropna().rename(columns={"Food code": "Food code", "Food description": "Food description"})
    df["Food code"] = df["Food code"].astype(str)
    df["Food description"] = df["Food description"].astype(str)

    # Prepare batches
    oai = OpenAI(api_key=API_KEY)
    total = len(df)
    num_batches = math.ceil(total / batch_size)
    added = 0

    for b in range(num_batches):
        chunk = df.iloc[b*batch_size:(b+1)*batch_size]
        documents = chunk["Food description"].tolist()
        metadatas = [{"Food code": fc} for fc in chunk["Food code"].tolist()]
        ids = [_stable_id(fc, desc) for fc, desc in zip(chunk["Food code"], chunk["Food description"])]

        # Embed and add
        embeddings = _embed_batch(oai, documents)

        # If your Chroma version supports upsert, prefer col.upsert(...).
        # Otherwise, add() will error on duplicate IDs; since we use stable IDs,
        # this keeps the operation idempotent across rebuild=False runs.
        col.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
        added += len(ids)
        print(f"[Chroma] Added {added}/{total}")

    print(f"[Chroma] Done. Persisted at {persist_dir}")
    return col

# --- Adapter to plug into DietAI24 (no LangChain) ---
from typing import List, Dict, Any, Callable
DocLike = Dict[str, Any]

class ChromaAdapter:
    def __init__(self, collection, embed_fn: Callable[[str], list[float]]):
        self.col = collection
        self.embed = embed_fn

    def __call__(self, query: str, k: int = 8) -> List[DocLike]:
        qvec = self.embed(query)
        out = self.col.query(
            query_embeddings=[qvec],
            n_results=k,
            include=["documents", "metadatas"]
        )
        docs: List[DocLike] = []
        docs_raw = out.get("documents", [[]])[0]
        metas_raw = out.get("metadatas", [[]])[0]
        for txt, meta in zip(docs_raw, metas_raw):
            docs.append({"page_content": txt or "", "metadata": meta or {}})
        return docs

def embed_text(text: str) -> list[float]:
    client = OpenAI(api_key=API_KEY)
    r = client.embeddings.create(model=EMBED_MODEL, input=text)
    return r.data[0].embedding
