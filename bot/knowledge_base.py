import os
import re
import json
import hashlib
import pickle
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

from bot import config


def compute_file_hash(filepath: Path) -> str:
    """Compute sha256 checksum of the dataset to detect changes."""
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            sha.update(chunk)
    return sha.hexdigest()


def stem_text(text: str) -> str:
    """Lightweight rule-based stemmer to unify plurals and verb inflections."""
    words = re.findall(r"\b[a-zA-Z]{2,}\b", text.lower())
    stemmed = []
    for w in words:
        if w.endswith("ies") and len(w) > 4:
            w = w[:-3] + "y"
        elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
            w = w[:-1]
        elif w.endswith("ing") and len(w) > 5:
            w = w[:-3]
        elif w.endswith("ed") and len(w) > 4:
            w = w[:-2]
        stemmed.append(w)
    return " ".join(stemmed)


class KnowledgeBase:
    """Manages FAQ dataset, vector store (FAISS), and TF-IDF fallback."""

    def __init__(self, csv_path: Optional[Path] = None, index_dir: Optional[Path] = None):
        self.csv_path = Path(csv_path) if csv_path else config.CSV_PATH
        self.index_dir = Path(index_dir) if index_dir else config.INDEX_DIR
        self.df: pd.DataFrame = pd.DataFrame()
        self.documents: List[str] = []
        
        # FAISS state
        self.index = None
        self.faiss_loaded = False
        self.embed_model: Optional[str] = None
        self.local_embedder: Optional[Dict[str, Any]] = None
        
        # TF-IDF state
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        
        # Ensure directories exist
        self.index_dir.mkdir(parents=True, exist_ok=True)
        config.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    def load_dataset(self) -> pd.DataFrame:
        """Load and validate the CSV dataset with robust path and encoding handling."""
        if not self.csv_path.exists():
            alt = config.PROJECT_ROOT / "faq_dataset.csv"
            if alt.exists():
                self.csv_path = alt
            else:
                alt2 = config.PROJECT_ROOT / "customer_service_chatbot_LLM" / "dataset" / "dataset.csv"
                if alt2.exists():
                    self.csv_path = alt2
                else:
                    raise FileNotFoundError(f"FAQ dataset not found at {self.csv_path}")

        try:
            self.df = pd.read_csv(self.csv_path, encoding="utf-8")
        except UnicodeDecodeError:
            self.df = pd.read_csv(self.csv_path, encoding="cp1252")

        # Standardize column names
        self.df.columns = [c.strip().lower() for c in self.df.columns]
        if "prompt" not in self.df.columns or "response" not in self.df.columns:
            raise ValueError(f"Dataset must contain 'prompt' and 'response' columns. Got: {list(self.df.columns)}")

        # Drop any nulls and strip whitespace
        self.df["prompt"] = self.df["prompt"].fillna("").astype(str).str.strip()
        self.df["response"] = self.df["response"].fillna("").astype(str).str.strip()
        self.df = self.df[(self.df["prompt"] != "") & (self.df["response"] != "")].reset_index(drop=True)

        # Build combined documents for richer semantic matching
        self.documents = [
            f"Question: {row['prompt']}\nAnswer: {row['response']}"
            for _, row in self.df.iterrows()
        ]
        return self.df

    def build_tfidf(self) -> None:
        """Build TF-IDF matrix with prompt repetition and stemming for high recall."""
        if self.df.empty:
            self.load_dataset()
        
        corpus = [
            stem_text(f"{row['prompt']} {row['prompt']} {row['prompt']} {row['response']}")
            for _, row in self.df.iterrows()
        ]
        self.tfidf_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True
        )
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(corpus)

    def search_tfidf(self, query: str, top_k: int = config.TOP_K) -> List[Dict[str, Any]]:
        """Retrieve top matches using TF-IDF cosine similarity."""
        if self.tfidf_vectorizer is None or self.tfidf_matrix is None:
            self.build_tfidf()

        stemmed_query = stem_text(query)
        query_vec = self.tfidf_vectorizer.transform([stemmed_query])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            score = float(scores[idx])
            row = self.df.iloc[idx]
            results.append({
                "index": int(idx),
                "prompt": row["prompt"],
                "response": row["response"],
                "score": score,
                "source": f"Row #{idx + 1}"
            })
        return results

    def _get_embedding_client(self):
        """Lazy load OpenAI client for embeddings."""
        from openai import OpenAI
        api_key = config.OPENAI_API_KEY
        if not api_key:
            return None
        return OpenAI(api_key=api_key)

    def get_embeddings_openai(self, texts: List[str]) -> np.ndarray:
        """Compute OpenAI text embeddings with normalization for cosine similarity."""
        client = self._get_embedding_client()
        if not client:
            raise ValueError("OPENAI_API_KEY is not set or invalid.")

        batch_size = 64
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.embeddings.create(
                model=config.EMBED_MODEL,
                input=batch
            )
            for item in resp.data:
                all_embeddings.append(item.embedding)

        vecs = np.array(all_embeddings, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        vecs = vecs / norms
        return vecs

    def build_faiss_index(self, force: bool = False) -> bool:
        """Build and persist FAISS index. Works online (OpenAI) or local (dense LSA)."""
        import faiss

        if self.df.empty:
            self.load_dataset()

        # Always ensure TF-IDF is built
        self.build_tfidf()

        current_hash = compute_file_hash(self.csv_path)
        meta_path = self.index_dir / "metadata.json"
        index_file = self.index_dir / "index.faiss"
        df_file = self.index_dir / "df.pkl"
        embedder_file = self.index_dir / "local_embedder.pkl"

        expected_model = config.EMBED_MODEL if config.HAS_OPENAI_EMBEDDINGS else "local-dense-lsa"

        if not force and index_file.exists() and meta_path.exists() and df_file.exists():
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("dataset_hash") == current_hash and meta.get("embed_model") == expected_model:
                    return self.load_faiss_index()
            except Exception:
                pass

        if config.HAS_OPENAI_EMBEDDINGS:
            embeddings = self.get_embeddings_openai(self.documents)
            dim = embeddings.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(embeddings)
            self.embed_model = config.EMBED_MODEL
        else:
            # Local dense LSA embeddings built from stemmed corpus
            corpus = [
                stem_text(f"{row['prompt']} {row['prompt']} {row['prompt']} {row['response']}")
                for _, row in self.df.iterrows()
            ]
            vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
            sparse_mat = vec.fit_transform(corpus)
            n_components = min(64, sparse_mat.shape[1] - 1)
            svd = TruncatedSVD(n_components=n_components, random_state=42)
            dense_vecs = svd.fit_transform(sparse_mat).astype(np.float32)
            norms = np.linalg.norm(dense_vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1e-10
            dense_vecs = dense_vecs / norms

            dim = dense_vecs.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(dense_vecs)

            self.local_embedder = {"vec": vec, "svd": svd}
            with open(embedder_file, "wb") as f:
                pickle.dump(self.local_embedder, f)
            self.embed_model = "local-dense-lsa"

        faiss.write_index(index, str(index_file))
        with open(df_file, "wb") as f:
            pickle.dump(self.df, f)

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "dataset_hash": current_hash,
                "num_rows": len(self.df),
                "embed_model": self.embed_model,
                "dimension": dim
            }, f, indent=2)

        self.index = index
        self.faiss_loaded = True
        return True

    def load_faiss_index(self) -> bool:
        """Load persisted FAISS index and local embedder if available."""
        import faiss

        index_file = self.index_dir / "index.faiss"
        df_file = self.index_dir / "df.pkl"
        meta_path = self.index_dir / "metadata.json"
        embedder_file = self.index_dir / "local_embedder.pkl"

        if not index_file.exists() or not df_file.exists():
            return False

        try:
            self.index = faiss.read_index(str(index_file))
            with open(df_file, "rb") as f:
                self.df = pickle.load(f)
            self.documents = [
                f"Question: {row['prompt']}\nAnswer: {row['response']}"
                for _, row in self.df.iterrows()
            ]

            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                self.embed_model = meta.get("embed_model")

            if self.embed_model == "local-dense-lsa" and embedder_file.exists():
                with open(embedder_file, "rb") as f:
                    self.local_embedder = pickle.load(f)

            # Ensure TF-IDF is also ready
            self.build_tfidf()

            self.faiss_loaded = True
            return True
        except Exception:
            self.faiss_loaded = False
            return False

    def search_faiss(self, query: str, top_k: int = config.TOP_K) -> List[Dict[str, Any]]:
        """Retrieve top matches from FAISS index using cosine similarity."""
        if not self.faiss_loaded or self.index is None:
            return self.search_tfidf(query, top_k=top_k)

        if self.embed_model == "local-dense-lsa":
            if not self.local_embedder:
                embedder_file = self.index_dir / "local_embedder.pkl"
                if embedder_file.exists():
                    with open(embedder_file, "rb") as f:
                        self.local_embedder = pickle.load(f)
                else:
                    return self.search_tfidf(query, top_k=top_k)

            stemmed_q = stem_text(query)
            q_sparse = self.local_embedder["vec"].transform([stemmed_q])
            sparse_scores = cosine_similarity(q_sparse, self.tfidf_matrix).flatten() if self.tfidf_matrix is not None else None

            q_dense = self.local_embedder["svd"].transform(q_sparse).astype(np.float32)
            q_norm = np.linalg.norm(q_dense, axis=1, keepdims=True)
            q_norm[q_norm == 0] = 1e-10
            q_dense = q_dense / q_norm

            scores, indices = self.index.search(q_dense, min(top_k * 2, len(self.df)))
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self.df):
                    continue
                row = self.df.iloc[idx]
                sp_score = float(sparse_scores[idx]) if sparse_scores is not None else 0.0
                dense_score = float(score)

                # Calibrated score: uses lexical alignment with dense contextual boost
                if sp_score >= 0.24:
                    calibrated = float(sp_score * 0.85 + dense_score * 0.15 * sp_score)
                else:
                    calibrated = sp_score  # preserve strict out-of-scope rejection

                results.append({
                    "index": int(idx),
                    "prompt": row["prompt"],
                    "response": row["response"],
                    "score": calibrated,
                    "source": f"Row #{idx + 1}"
                })
            results.sort(key=lambda x: x["score"], reverse=True)
            return results[:top_k]

        # Online OpenAI embeddings
        if not config.HAS_OPENAI_EMBEDDINGS:
            return self.search_tfidf(query, top_k=top_k)
        client = self._get_embedding_client()
        if not client:
            return self.search_tfidf(query, top_k=top_k)

        resp = client.embeddings.create(
            model=config.EMBED_MODEL,
            input=[f"Question: {query}"]
        )
        q_vec = np.array([resp.data[0].embedding], dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm

        scores, indices = self.index.search(q_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.df):
                continue
            row = self.df.iloc[idx]
            results.append({
                "index": int(idx),
                "prompt": row["prompt"],
                "response": row["response"],
                "score": float(score),
                "source": f"Row #{idx + 1}"
            })
        return results
