"""DuckDB 2.0 Vector Database over Rotmensch et al. (2017) Health Knowledge Graph & IVF-Flat ANN."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from sklearn.cluster import KMeans

from lab2learn.datasets import data_path

EMBEDDING_DIM = 64
_SYM_TOKEN_RE = re.compile(r"^(.*?)\s*\(([0-9]*\.?[0-9]+)\)\s*$")


def load_rotmensch_edges(
    csv_path: Path | None = None,
) -> tuple[list[str], list[str], list[tuple[int, int, float]]]:
    """Parse Rotmensch et al. (2017) DerivedKnowledgeGraph_final.csv into indexed edges."""
    path = csv_path or data_path("health_kg", "rotmensch_disease_symptoms.csv")
    diseases: list[str] = []
    symptoms_map: dict[str, int] = {}
    symptoms: list[str] = []
    edges: list[tuple[int, int, float]] = []

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            dname = (row.get("Diseases") or "").strip().lower()
            raw_syms = row.get("Symptoms") or ""
            if not dname:
                continue
            d_idx = len(diseases)
            diseases.append(dname)
            seen_sym: set[int] = set()
            for chunk in raw_syms.split(","):
                m = _SYM_TOKEN_RE.match(chunk.strip())
                if not m:
                    continue
                sname = m.group(1).strip().lower()
                inc = float(m.group(2))
                if not sname:
                    continue
                if sname not in symptoms_map:
                    symptoms_map[sname] = len(symptoms)
                    symptoms.append(sname)
                s_idx = symptoms_map[sname]
                if s_idx not in seen_sym:
                    seen_sym.add(s_idx)
                    edges.append((d_idx, s_idx, inc))
    return diseases, symptoms, edges


def compute_ppmi_svd_embeddings(
    n_diseases: int,
    n_symptoms: int,
    edges: list[tuple[int, int, float]],
    dim: int = EMBEDDING_DIM,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute L2-normalized clinical embeddings via Positive PMI + Truncated SVD.

    Disease and symptom embeddings share the exact same latent clinical space, so
    `cosine(disease_vec, mean(symptom_vecs))` directly scores pathophysiological alignment.
    """
    mat = np.zeros((n_diseases, n_symptoms), dtype=np.float64)
    for d_i, s_i, inc in edges:
        mat[d_i, s_i] = inc

    total = float(mat.sum())
    p_d = mat.sum(axis=1, keepdims=True) / max(total, 1e-12)
    p_s = mat.sum(axis=0, keepdims=True) / max(total, 1e-12)
    p_ds = mat / max(total, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log2(np.where(p_ds > 0, p_ds / np.maximum(p_d * p_s, 1e-12), 1.0))
    ppmi = np.maximum(pmi, 0.0) * np.sqrt(mat + 1e-4)

    u, s, vt = np.linalg.svd(ppmi, full_matrices=False)
    k = min(dim, len(s))
    s_sqrt = np.sqrt(np.maximum(s[:k], 1e-12))
    d_emb = u[:, :k] * s_sqrt[np.newaxis, :]
    s_emb = vt[:k, :].T * s_sqrt[np.newaxis, :]

    if k < dim:
        d_emb = np.pad(d_emb, ((0, 0), (0, dim - k)))
        s_emb = np.pad(s_emb, ((0, 0), (0, dim - k)))

    d_norms = np.linalg.norm(d_emb, axis=1, keepdims=True)
    s_norms = np.linalg.norm(s_emb, axis=1, keepdims=True)
    d_emb = d_emb / np.maximum(d_norms, 1e-12)
    s_emb = s_emb / np.maximum(s_norms, 1e-12)
    return d_emb.astype(np.float32), s_emb.astype(np.float32)


def connect_health_vector_db(
    csv_path: Path | None = None,
    dim: int = EMBEDDING_DIM,
) -> duckdb.DuckDBPyConnection:
    """Create a DuckDB 2.0 Health Knowledge Graph database matching `labs/2026/06-dbvec`.

    Tables:
      - disease(disease_id INTEGER PRIMARY KEY, name VARCHAR UNIQUE)
      - symptom(symptom_id INTEGER PRIMARY KEY, name VARCHAR UNIQUE)
      - disease_symptom(disease_id INTEGER, symptom_id INTEGER, incidence FLOAT)
      - disease_embedding(disease_id INTEGER PRIMARY KEY, embedding FLOAT[64])
      - symptom_embedding(symptom_id INTEGER PRIMARY KEY, embedding FLOAT[64])
    """
    diseases, symptoms, edges = load_rotmensch_edges(csv_path)
    d_emb, s_emb = compute_ppmi_svd_embeddings(len(diseases), len(symptoms), edges, dim=dim)

    con = duckdb.connect(":memory:")
    con.execute(
        f"""
        CREATE TABLE disease (
            disease_id INTEGER PRIMARY KEY,
            name VARCHAR UNIQUE
        );
        CREATE TABLE symptom (
            symptom_id INTEGER PRIMARY KEY,
            name VARCHAR UNIQUE
        );
        CREATE TABLE disease_symptom (
            disease_id INTEGER,
            symptom_id INTEGER,
            incidence DOUBLE,
            PRIMARY KEY (disease_id, symptom_id)
        );
        CREATE TABLE disease_embedding (
            disease_id INTEGER PRIMARY KEY,
            embedding FLOAT[{dim}]
        );
        CREATE TABLE symptom_embedding (
            symptom_id INTEGER PRIMARY KEY,
            embedding FLOAT[{dim}]
        );
        """
    )
    con.executemany(
        "INSERT INTO disease VALUES (?, ?)",
        [(i + 1, name) for i, name in enumerate(diseases)],
    )
    con.executemany(
        "INSERT INTO symptom VALUES (?, ?)",
        [(i + 1, name) for i, name in enumerate(symptoms)],
    )
    con.executemany(
        "INSERT INTO disease_symptom VALUES (?, ?, ?)",
        [(d_i + 1, s_i + 1, inc) for d_i, s_i, inc in edges],
    )
    con.executemany(
        "INSERT INTO disease_embedding VALUES (?, ?)",
        [(i + 1, d_emb[i].tolist()) for i in range(len(diseases))],
    )
    con.executemany(
        "INSERT INTO symptom_embedding VALUES (?, ?)",
        [(i + 1, s_emb[i].tolist()) for i in range(len(symptoms))],
    )
    return con


def disease_pair_similarity(
    con: duckdb.DuckDBPyConnection,
    disease_a: str,
    disease_b: str,
) -> float:
    """Compute DuckDB native `array_cosine_similarity` between two diseases."""
    row = con.execute(
        """
        SELECT array_cosine_similarity(ea.embedding, eb.embedding) AS cos_sim
        FROM disease da
        JOIN disease_embedding ea ON da.disease_id = ea.disease_id
        JOIN disease db ON db.name = LOWER(?)
        JOIN disease_embedding eb ON db.disease_id = eb.disease_id
        WHERE da.name = LOWER(?)
        """,
        [disease_b, disease_a],
    ).fetchone()
    if row is None:
        raise KeyError(f"Disease not found in Health KG: '{disease_a}' or '{disease_b}'")
    return float(row[0])


def similar_diseases(
    con: duckdb.DuckDBPyConnection,
    disease_name: str,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Find top-k most similar diseases using DuckDB native cosine similarity."""
    rows = con.execute(
        """
        WITH target AS (
            SELECT d.disease_id, e.embedding
            FROM disease d
            JOIN disease_embedding e ON d.disease_id = e.disease_id
            WHERE d.name = LOWER(?)
        )
        SELECT
            d.name AS disease,
            ROUND(array_cosine_similarity(e.embedding, t.embedding), 4) AS cosine_similarity,
            ROUND(array_distance(e.embedding, t.embedding), 4) AS l2_distance
        FROM disease d
        JOIN disease_embedding e ON d.disease_id = e.disease_id
        CROSS JOIN target t
        WHERE d.disease_id <> t.disease_id
        ORDER BY cosine_similarity DESC
        LIMIT ?
        """,
        [disease_name, top_k],
    ).fetchall()
    return [
        {"disease": str(r[0]), "cosine_similarity": float(r[1]), "l2_distance": float(r[2])}
        for r in rows
    ]


def hybrid_rrf_diagnosis(
    con: duckdb.DuckDBPyConnection,
    symptom_names: list[str],
    top_k: int = 10,
    rrf_k: int = 20,
    alpha_vector: float = 0.5,
) -> list[dict[str, Any]]:
    """Rank candidate diseases by fusing Symbolic IDF-Incidence SQL + DuckDB Vector Cosine via RRF.

    alpha_vector in [0, 1] controls the blend:
      score(d) = (1 - alpha) / (rrf_k + rank_symbolic(d)) + alpha / (rrf_k + rank_vector(d))
    """
    norm_syms = [s.strip().lower() for s in symptom_names if s.strip()]
    if not norm_syms:
        return []

    placeholders = ", ".join(["?"] * len(norm_syms))
    # 1. Symbolic IDF-weighted incidence ranking in DuckDB SQL
    sym_rows = con.execute(
        f"""
        WITH sym_idf AS (
            SELECT
                s.symptom_id,
                s.name,
                LN((SELECT COUNT(*)::DOUBLE FROM disease) / COUNT(DISTINCT ds.disease_id)) AS idf
            FROM symptom s
            JOIN disease_symptom ds ON s.symptom_id = ds.symptom_id
            GROUP BY s.symptom_id, s.name
        )
        SELECT
            d.disease_id,
            d.name,
            SUM(ds.incidence * si.idf) AS sym_score,
            COUNT(DISTINCT si.symptom_id) AS matched_symptoms
        FROM disease d
        JOIN disease_symptom ds ON d.disease_id = ds.disease_id
        JOIN sym_idf si ON ds.symptom_id = si.symptom_id
        WHERE si.name IN ({placeholders})
        GROUP BY d.disease_id, d.name
        ORDER BY matched_symptoms DESC, sym_score DESC
        """,
        norm_syms,
    ).fetchall()

    # 2. Dense query centroid from matched symptom embeddings -> DuckDB cosine scan
    svecs = con.execute(
        f"""
        SELECT se.embedding
        FROM symptom s
        JOIN symptom_embedding se ON s.symptom_id = se.symptom_id
        WHERE s.name IN ({placeholders})
        """,
        norm_syms,
    ).fetchall()
    if not svecs:
        return []

    centroid = np.mean([np.array(r[0], dtype=np.float32) for r in svecs], axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm > 0:
        centroid = centroid / norm
    dim = len(centroid)

    vec_rows = con.execute(
        f"""
        SELECT
            d.disease_id,
            d.name,
            array_cosine_similarity(e.embedding, ?::FLOAT[{dim}]) AS cos_sim
        FROM disease d
        JOIN disease_embedding e ON d.disease_id = e.disease_id
        ORDER BY cos_sim DESC
        """,
        [centroid.tolist()],
    ).fetchall()

    sym_rank = {int(r[0]): (idx + 1, float(r[2]), int(r[3])) for idx, r in enumerate(sym_rows)}
    vec_rank = {int(r[0]): (idx + 1, str(r[1]), float(r[2])) for idx, r in enumerate(vec_rows)}

    fused: list[dict[str, Any]] = []
    fallback_rank = len(vec_rows) + 1
    for did, (v_rk, dname, cos_sim) in vec_rank.items():
        s_rk, sym_score, matched = sym_rank.get(did, (fallback_rank, 0.0, 0))
        rrf = (1.0 - alpha_vector) / (rrf_k + s_rk) + alpha_vector / (rrf_k + v_rk)
        fused.append(
            {
                "disease": dname,
                "rrf_score": round(rrf, 6),
                "matched_symptoms": matched,
                "symbolic_score": round(sym_score, 4),
                "symbolic_rank": s_rk if matched > 0 else None,
                "vector_cosine": round(cos_sim, 4),
                "vector_rank": v_rk,
            }
        )
    fused.sort(key=lambda x: (-x["rrf_score"], -x["vector_cosine"]))
    return fused[:top_k]


@dataclass(frozen=True)
class IvfBenchmarkRow:
    """Recall@k and candidate-fraction metrics for an IVF-Flat nprobe configuration."""

    nlist: int
    nprobe: int
    recall_at_k: float
    candidate_fraction: float


class GlassBoxIVFFlat:
    """Educational from-scratch Inverted File (IVF-Flat) ANN index using k-means Voronoi cells."""

    def __init__(self, nlist: int = 12, seed: int = 42) -> None:
        self.nlist = nlist
        self.seed = seed
        self.centroids: np.ndarray | None = None
        self.vectors: np.ndarray | None = None
        self.inverted_lists: dict[int, list[int]] = {}

    def fit(self, vectors: np.ndarray) -> GlassBoxIVFFlat:
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = arr / np.maximum(norms, 1e-12)
        self.vectors = arr
        k = min(self.nlist, len(arr))
        km = KMeans(n_clusters=k, n_init=10, random_state=self.seed)
        labels = km.fit_predict(arr)
        c = km.cluster_centers_.astype(np.float32)
        c = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
        self.centroids = c
        self.inverted_lists = {i: [] for i in range(k)}
        for idx, cid in enumerate(labels):
            self.inverted_lists[int(cid)].append(idx)
        return self

    def search(
        self,
        query: np.ndarray,
        top_k: int = 10,
        nprobe: int = 3,
    ) -> tuple[list[int], int]:
        if self.centroids is None or self.vectors is None:
            raise RuntimeError("Call fit() before search().")
        q = np.asarray(query, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        c_scores = self.centroids @ q
        probe_cells = np.argsort(-c_scores)[: max(1, min(nprobe, len(self.centroids)))]
        candidates: list[int] = []
        for cid in probe_cells:
            candidates.extend(self.inverted_lists[int(cid)])
        if not candidates:
            return [], 0
        cand_arr = np.array(candidates, dtype=np.int64)
        sims = self.vectors[cand_arr] @ q
        order = np.argsort(-sims)[:top_k]
        return [int(cand_arr[i]) for i in order], len(candidates)

    def benchmark_nprobe_sweep(
        self,
        queries: np.ndarray,
        top_k: int = 10,
        nprobe_values: list[int] | None = None,
    ) -> list[IvfBenchmarkRow]:
        """Measure Recall@k and average candidate scan fraction across nprobe values."""
        if self.vectors is None or self.centroids is None:
            raise RuntimeError("Call fit() first.")
        q_arr = np.asarray(queries, dtype=np.float32)
        q_arr = q_arr / np.maximum(np.linalg.norm(q_arr, axis=1, keepdims=True), 1e-12)
        exact_sims = q_arr @ self.vectors.T
        exact_topk = [set(np.argsort(-exact_sims[i])[:top_k].tolist()) for i in range(len(q_arr))]

        probes = nprobe_values or [1, 2, 3, 4, 6, 8, len(self.centroids)]
        results: list[IvfBenchmarkRow] = []
        n_total = len(self.vectors)
        for nprobe in probes:
            recalls: list[float] = []
            fracs: list[float] = []
            for qi in range(len(q_arr)):
                approx, n_cand = self.search(q_arr[qi], top_k=top_k, nprobe=nprobe)
                recalls.append(len(set(approx) & exact_topk[qi]) / top_k)
                fracs.append(n_cand / n_total)
            results.append(
                IvfBenchmarkRow(
                    nlist=len(self.centroids),
                    nprobe=nprobe,
                    recall_at_k=float(np.mean(recalls)),
                    candidate_fraction=float(np.mean(fracs)),
                )
            )
        return results
