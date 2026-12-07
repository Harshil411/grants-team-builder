"""Faculty evidence index: ChromaDB (dense) + BM25 (sparse) + side tables.

Build once with `uv run python scripts/build_index.py`; the app only reads it.

Why hybrid? Dense embeddings capture topical similarity ("neural circuits" ~ "brain
networks") but miss exact identifiers and jargon (acronyms, method names, organism
names); BM25 is the opposite. Reciprocal Rank Fusion (RRF, k=60) merges the two ranked
lists without needing their scores to be on the same scale (Primer 11).

IMPORTANT: RRF scores are rank-based and uncalibrated, so they are only used for
ORDERING. Every relevance threshold ("does this person really cover the area?") uses
the raw dense cosine similarity, which we compute for BM25-only hits too.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import bm25s
import chromadb
import numpy as np
from chromadb import Documents, EmbeddingFunction, Embeddings

from ..config import INDEX_DIR, RAW_DIR, get_settings, load_scoring_config
from .graph import build_coauthor_counts
from .load import FacultyData, load_faculty_data
from .metrics import compute_author_metrics, compute_pub_metrics

COLLECTION = "cos_publications"
MANIFEST = "manifest.json"
TABLES = "tables.pkl"
BM25_DIR = "bm25"
CHROMA_DIR = "chroma"


# ---------------------------------------------------------------- embeddings ----
class OllamaEmbeddings(EmbeddingFunction):
    """Optional backend: the course's Ollama server (qwen3-embedding:8b, VPN needed).
    Ported from Lab 3 (rag_reranker/build_index.py)."""

    def __init__(self, endpoint: str, model: str):
        from openai import OpenAI
        self.client = OpenAI(base_url=endpoint, api_key="ollama")
        self.model = model

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002 (chroma's signature)
        resp = self.client.embeddings.create(model=self.model, input=list(input))
        return [np.asarray(d.embedding, dtype=np.float32) for d in resp.data]

    @staticmethod
    def name() -> str:
        return "ollama-openai-compatible"


def make_embedding_function() -> tuple[EmbeddingFunction, str]:
    """Return (embedding function, model label). The label is stored in the manifest
    so a query can never be embedded with a different model than the index was."""
    emb = get_settings().embed
    if emb.backend == "ollama":
        if not emb.ollama_endpoint:
            raise RuntimeError("EMBED_BACKEND=ollama but OLLAMA_ENDPOINT is not set")
        return OllamaEmbeddings(emb.ollama_endpoint, emb.ollama_model), \
            f"ollama:{emb.ollama_model}"
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    return DefaultEmbeddingFunction(), "local:all-MiniLM-L6-v2(onnx)"


# ---------------------------------------------------------------- doc text ------
def embed_text(row, abstract_chars: int) -> str:
    """What one publication 'says' for retrieval: title, author keywords, abstract."""
    parts = [row["title"]]
    if row["author_keywords"]:
        parts.append("Keywords: " + row["author_keywords"])
    if row["abstract"]:
        parts.append(row["abstract"][:abstract_chars])
    return ". ".join(p.strip().rstrip(".") for p in parts if p) + "."


def bm25_text(row, abstract_chars: int) -> str:
    """BM25 also gets the Scopus index keywords and the venue (exact-term signals)."""
    return " ".join([embed_text(row, abstract_chars), row["index_keywords"],
                     row["source_title"]])


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def data_fingerprint() -> dict:
    out = {}
    for name in ("authors.csv", "publications.csv", "publications_scopus_update.csv"):
        for cand in (RAW_DIR / name, RAW_DIR / f"{name}.zip"):
            if cand.exists():
                out[name] = {"file": cand.name, "sha": _file_sha(cand)}
                break
    return out


# ---------------------------------------------------------------- build ---------
def build_index(progress=print, index_dir: Path = INDEX_DIR) -> dict:
    cfg = load_scoring_config()
    chars = cfg["publications"]["embed_abstract_chars"]
    index_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    progress("Loading and cleaning faculty CSVs…")
    fd = load_faculty_data()
    authors = compute_author_metrics(fd)
    pubs = compute_pub_metrics(fd)
    coauthors = build_coauthor_counts(pubs, cfg["cohesion"]["max_authors_per_edge_paper"])
    dept_by_fid = authors["dept_code"].to_dict()
    dept_name_by_fid = authors["department"].to_dict()
    name_by_fid = authors["name"].to_dict()
    all_depts = sorted(authors["dept_code"].unique())

    eids = pubs.index.tolist()
    docs = [embed_text(r, chars) for _, r in pubs.iterrows()]

    # ---- ChromaDB (dense) -------------------------------------------------------
    ef, model_label = make_embedding_function()
    client = chromadb.PersistentClient(path=str(index_dir / CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION)  # rebuilds are idempotent
    except Exception:
        pass
    col = client.create_collection(COLLECTION, embedding_function=ef,
                                   configuration={"hnsw": {"space": "cosine"}},
                                   metadata={"embed_model": model_label})
    batch = min(1000, client.get_max_batch_size())
    progress(f"Embedding {len(docs):,} publications with {model_label} "
             f"(batches of {batch})…")
    for i in range(0, len(docs), batch):
        sl = slice(i, i + batch)
        metas = []
        for eid in eids[sl]:
            row = pubs.loc[eid]
            # Chroma metadata must be scalar and non-null. One boolean per department
            # lets a department restriction run INSIDE the vector search (where=...),
            # so filtering never starves small departments after a global top-k.
            depts = {dept_by_fid[f] for f in row["faculty_ids"] if f in dept_by_fid}
            fids = [f for f in row["faculty_ids"] if f in name_by_fid]
            # Requirement 21: author, department, year and journal live WITH the vector
            # (scalar strings — Chroma metadata cannot hold lists or None).
            meta = {"eid": eid, "year": int(row["year"]) if row["year"] is not None
                    and not (isinstance(row["year"], float) and np.isnan(row["year"])) else 0,
                    "cited_by": int(row["cited_by"]), "n_authors": int(row["n_authors"]),
                    "journal": (row["source_title"] or "")[:250],
                    "faculty_ids": ";".join(fids),
                    "faculty": "; ".join(name_by_fid[f] for f in fids)[:500],
                    "departments": "; ".join(sorted({dept_name_by_fid[f] for f in fids}))}
            meta.update({f"dept_{d}": (d in depts) for d in all_depts})
            metas.append(meta)
        col.add(ids=eids[sl], documents=docs[sl], metadatas=metas)
        progress(f"  embedded {min(i + batch, len(docs)):,}/{len(docs):,}")

    # ---- BM25 (sparse) ----------------------------------------------------------
    progress("Building BM25 index…")
    bm_docs = [bm25_text(r, chars) for _, r in pubs.iterrows()]
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize(bm_docs, stopwords="en", show_progress=False),
                    show_progress=False)
    retriever.save(str(index_dir / BM25_DIR), show_progress=False)

    # ---- side tables + manifest ---------------------------------------------------
    with open(index_dir / TABLES, "wb") as fh:
        pickle.dump({"authors": authors, "pubs": pubs, "eids": eids,
                     "pub_faculty": fd.pub_faculty, "faculty_pubs": fd.faculty_pubs,
                     "coauthors": coauthors}, fh)
    manifest = {"built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "embed_model": model_label, "n_publications": len(eids),
                "n_faculty": len(authors), "n_coauthor_pairs": len(coauthors),
                "data": data_fingerprint(), "seconds": round(time.time() - t0, 1)}
    (index_dir / MANIFEST).write_text(json.dumps(manifest, indent=2))
    progress(f"Done in {manifest['seconds']}s: {manifest}")
    return manifest


# ---------------------------------------------------------------- query time ----
@dataclass
class Hit:
    eid: str
    cosine: float      # raw dense similarity (used for thresholds)
    rrf: float         # fused rank score (used for ordering only)
    dense_rank: int | None
    bm25_rank: int | None


class IndexMissing(RuntimeError):
    pass


class FacultyIndex:
    """Read-only handle used by the app (wrap in st.cache_resource)."""

    def __init__(self, index_dir: Path = INDEX_DIR):
        manifest_path = index_dir / MANIFEST
        if not manifest_path.exists():
            raise IndexMissing("faculty index not built — run "
                               "`python scripts/build_index.py` (the app also builds it on "
                               "first launch)")
        self.manifest = json.loads(manifest_path.read_text())
        with open(index_dir / TABLES, "rb") as fh:
            t = pickle.load(fh)
        self.authors = t["authors"]
        self.pubs = t["pubs"]
        self.eids: list[str] = t["eids"]
        self.pub_faculty: dict[str, list[str]] = t["pub_faculty"]
        self.faculty_pubs: dict[str, list[str]] = t["faculty_pubs"]
        self.coauthors: dict[str, int] = t["coauthors"]
        self._eid_pos = {e: i for i, e in enumerate(self.eids)}

        self.ef, model_label = make_embedding_function()
        if model_label != self.manifest["embed_model"]:
            raise IndexMissing(f"index was built with {self.manifest['embed_model']} but "
                               f"the current setting is {model_label}; rebuild the index")
        client = chromadb.PersistentClient(path=str(index_dir / CHROMA_DIR))
        self.col = client.get_collection(COLLECTION, embedding_function=self.ef)
        self.bm25 = bm25s.BM25.load(str(index_dir / BM25_DIR), show_progress=False)
        self.dept_codes = sorted(self.authors["dept_code"].unique())
        self._dept_masks: dict[tuple, np.ndarray] = {}

    @property
    def phrase_df(self) -> dict[str, int]:
        """Document frequency of word bigrams in publication titles + keywords. Used by
        the no-LLM fallback to keep only phrases that researchers actually write."""
        if not hasattr(self, "_phrase_df"):
            import re
            from collections import Counter
            df: Counter = Counter()
            for title, ak, ik in zip(self.pubs["title"], self.pubs["author_keywords"],
                                     self.pubs["index_keywords"]):
                words = re.findall(r"[a-z][a-z\-]{2,}", f"{title} {ak} {ik}".lower())
                df.update({f"{a} {b}" for a, b in zip(words, words[1:])})
            self._phrase_df = {k: v for k, v in df.items() if v >= 3}
        return self._phrase_df

    @property
    def stale(self) -> bool:
        """True when the CSVs on disk differ from the ones the index was built from."""
        return data_fingerprint() != self.manifest.get("data")

    # -- helpers --------------------------------------------------------------------
    def _embed(self, text: str) -> np.ndarray:
        v = np.asarray(self.ef([text])[0], dtype=np.float32)
        return v / (np.linalg.norm(v) or 1.0)

    def _dept_mask(self, depts: tuple[str, ...]) -> np.ndarray:
        if depts not in self._dept_masks:
            allowed = set(self.authors.index[self.authors["dept_code"].isin(depts)])
            self._dept_masks[depts] = np.array(
                [1.0 if set(self.pub_faculty[e]) & allowed else 0.0 for e in self.eids])
        return self._dept_masks[depts]

    def cosines(self, qvec: np.ndarray, eids: list[str]) -> dict[str, float]:
        """Exact cosine between the query and stored embeddings (for BM25-only hits)."""
        if not eids:
            return {}
        got = self.col.get(ids=eids, include=["embeddings"])
        out = {}
        for eid, emb in zip(got["ids"], got["embeddings"]):
            v = np.asarray(emb, dtype=np.float32)
            out[eid] = float(qvec @ (v / (np.linalg.norm(v) or 1.0)))
        return out

    # -- the hybrid search ------------------------------------------------------------
    def hybrid_search(self, query: str, *, dense_k: int = 80, bm25_k: int = 80,
                      rrf_k: int = 60, keep: int = 100,
                      departments: list[str] | None = None) -> list[Hit]:
        """Dense + BM25 -> RRF. `departments` (dept codes) restricts BOTH retrievers
        before ranking. Deterministic: ties are broken by eid."""
        depts = tuple(sorted(departments)) if departments else None
        qvec = self._embed(query)

        where = None
        if depts:
            clauses = [{f"dept_{d}": True} for d in depts]
            where = clauses[0] if len(clauses) == 1 else {"$or": clauses}
        n = min(dense_k, self.col.count())
        res = self.col.query(query_embeddings=[qvec.tolist()], n_results=n, where=where,
                             include=["distances"])
        dense = [(eid, 1.0 - float(d)) for eid, d in zip(res["ids"][0], res["distances"][0])]
        dense.sort(key=lambda x: (-round(x[1], 9), x[0]))

        q_tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        mask = self._dept_mask(depts) if depts else None
        docs, scores = self.bm25.retrieve(q_tokens, k=min(bm25_k, len(self.eids)),
                                          show_progress=False, weight_mask=mask)
        sparse = [(self.eids[int(i)], float(s)) for i, s in zip(docs[0], scores[0]) if s > 0]
        sparse.sort(key=lambda x: (-round(x[1], 9), x[0]))

        fused: dict[str, Hit] = {}
        for rank, (eid, cos) in enumerate(dense, start=1):
            fused[eid] = Hit(eid, cos, 1.0 / (rrf_k + rank), rank, None)
        for rank, (eid, _s) in enumerate(sparse, start=1):
            if eid in fused:
                fused[eid].rrf += 1.0 / (rrf_k + rank)
                fused[eid].bm25_rank = rank
            else:
                fused[eid] = Hit(eid, float("nan"), 1.0 / (rrf_k + rank), None, rank)
        missing = [e for e, h in fused.items() if np.isnan(h.cosine)]
        for eid, cos in self.cosines(qvec, missing).items():
            fused[eid].cosine = cos
        hits = sorted(fused.values(), key=lambda h: (-round(h.rrf, 12), h.eid))
        return hits[:keep]


def load_index_or_none() -> FacultyIndex | None:
    try:
        return FacultyIndex()
    except IndexMissing:
        return None


__all__ = ["FacultyIndex", "IndexMissing", "Hit", "build_index", "load_index_or_none",
           "FacultyData"]
