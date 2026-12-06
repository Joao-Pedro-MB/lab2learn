"""Deterministically generate the 4 high-DPI README showcase figures from real lab2learn data."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from lab2learn import agents, clinical_ml, datasets, graphs, plotting, sql_lab, vector_db

OUT_DIR = Path(__file__).resolve().parent.parent / "assets" / "figures"


def fig_01_algebra_and_sql() -> None:
    con_mob = datasets.connect_mobility_duckdb()
    con_bio = datasets.connect_nhanes_faers_duckdb()

    cpm = sql_lab.compute_cpm_schedule(con_mob)
    signals = sql_lab.compute_faers_safety_signals(con_bio, min_cooccurrence=20, top_n=7)

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2))
    for row in cpm.iter_rows(named=True):
        color = plotting.PALETTE["rose"] if row["is_critical"] else plotting.PALETTE["blue"]
        axes[0].barh(row["id"], max(row["duration_days"], 0.25), left=row["es"], color=color)
        if row["slack"] > 0:
            axes[0].barh(row["id"], row["slack"], left=row["ef"], color="#CBD5E1", hatch="//")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Project Day")
    axes[0].set_title("Pure DuckDB Recursive CPM Schedule (Red = Critical)")

    labels = [f"{s.drug_name[:12]} → {s.event_name[:16]}" for s in signals]
    axes[1].barh(labels[::-1], [s.ic for s in signals][::-1], color=plotting.PALETTE["teal"])
    axes[1].set_xlabel("Bayesian Information Component (IC)")
    axes[1].set_title("FDA FAERS Pharmacovigilance Safety Signals")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "01_algebra_and_sql_showcase.png")
    plt.close(fig)


def fig_02_graphs_and_networks() -> None:
    karate = nx.karate_club_graph()
    k_comms, k_q = graphs.detect_communities_louvain(karate, seed=42)
    k_pr = graphs.pagerank_power_iteration(karate)

    sd_g = nx.Graph()
    with datasets.data_path("networks", "symptoms_disease_nodes.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sd_g.add_node(row["NAME"], mesh=row["MESH"])
    with datasets.data_path("networks", "symptoms_disease_edges.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            w = float(row["WEIGHT"])
            if w >= 0.35:
                sd_g.add_edge(row["SOURCE"], row["TARGET"], weight=w)
    lcc = sd_g.subgraph(max(nx.connected_components(sd_g), key=len)).copy()
    btw = nx.betweenness_centrality(lcc, k=min(100, lcc.number_of_nodes()), seed=42)
    top_b = sorted(btw.items(), key=lambda x: -x[1])[:4]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2))
    pos = nx.spring_layout(karate, seed=42)
    cols = ["#2563EB", "#E11D48", "#0D9488", "#D97706"]
    n_col = [cols[next(i for i, c in enumerate(k_comms) if n in c) % len(cols)] for n in karate]
    nx.draw_networkx(
        karate,
        pos=pos,
        ax=axes[0],
        node_color=n_col,
        node_size=[3600 * k_pr[n] for n in karate],
        edge_color="#CBD5E1",
        font_size=7,
        font_color="white",
    )
    axes[0].set_title(f"Zachary's Karate Club (Louvain Q={k_q:.3f})")
    axes[0].axis("off")

    axes[1].scatter(
        [lcc.degree(n) for n in lcc],
        [btw[n] for n in lcc],
        alpha=0.55,
        s=22,
        color=plotting.PALETTE["violet"],
    )
    for name, score in top_b:
        axes[1].annotate(
            name[:18],
            (lcc.degree(name), score),
            fontsize=7.5,
            xytext=(4, 3),
            textcoords="offset points",
        )
    axes[1].set_xlabel("Node Degree")
    axes[1].set_ylabel("Brandes Betweenness")
    axes[1].set_title("Human Symptoms–Disease Network: Hubs vs. Bridges")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "02_graphs_and_networks_showcase.png")
    plt.close(fig)


def fig_03_vector_db_and_hybrid_rag() -> None:
    con = vector_db.connect_health_vector_db()
    d_vecs = np.array(
        [
            r[0]
            for r in con.execute(
                "SELECT embedding FROM disease_embedding ORDER BY disease_id"
            ).fetchall()
        ],
        dtype=np.float32,
    )
    s_vecs = np.array(
        [
            r[0]
            for r in con.execute(
                "SELECT embedding FROM symptom_embedding ORDER BY symptom_id"
            ).fetchall()
        ],
        dtype=np.float32,
    )
    dnames = [r[0] for r in con.execute("SELECT name FROM disease ORDER BY disease_id").fetchall()]
    ivf = vector_db.GlassBoxIVFFlat(nlist=12, seed=42).fit(d_vecs)
    sweep = ivf.benchmark_nprobe_sweep(s_vecs[:60], top_k=10, nprobe_values=[1, 2, 3, 4, 6, 8, 12])

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2))
    axes[0].plot(
        [b.candidate_fraction * 100 for b in sweep],
        [b.recall_at_k * 100 for b in sweep],
        marker="o",
        linewidth=2.3,
        color=plotting.PALETTE["blue"],
    )
    for b in sweep:
        axes[0].annotate(
            f"p={b.nprobe}",
            (b.candidate_fraction * 100, b.recall_at_k * 100),
            xytext=(4, -10),
            textcoords="offset points",
            fontsize=8,
        )
    axes[0].set_xlabel("% of Vectors Scanned")
    axes[0].set_ylabel("Recall@10 (%)")
    axes[0].set_title("IVF-Flat ANN Index: Recall@10 vs. Scan Budget")

    u, s, _ = np.linalg.svd(d_vecs - d_vecs.mean(axis=0), full_matrices=False)
    coords = u[:, :2] * s[:2]
    axes[1].scatter(coords[:, 0], coords[:, 1], alpha=0.35, s=22, color="#64748B")
    for h in [
        "heart attack",
        "angina",
        "congestive heart failure",
        "asthma",
        "pneumonia",
        "urinary tract infection",
        "cirrhosis of the liver",
    ]:
        if h in dnames:
            idx = dnames.index(h)
            axes[1].scatter(coords[idx, 0], coords[idx, 1], s=58, color=plotting.PALETTE["rose"])
            axes[1].annotate(
                h,
                (coords[idx, 0], coords[idx, 1]),
                fontsize=7.5,
                xytext=(4, 3),
                textcoords="offset points",
            )
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].set_title("Rotmensch Health KG: 2D PCA Disease Embedding Space")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "03_vector_db_and_hybrid_rag_showcase.png")
    plt.close(fig)


def fig_04_clinical_ml_and_agents() -> None:
    hf = datasets.load_heart_failure()
    clean = clinical_ml.benchmark_heart_failure_models(hf, include_leaky_time=False)
    leaky = clinical_ml.benchmark_heart_failure_models(hf, include_leaky_time=True)

    cases = datasets.load_cabot_cases()
    naive_fp: list[int] = []
    clean_fp: list[int] = []
    ids: list[str] = []
    for c in cases:
        raw = [
            e.canonical
            for e in agents.extract_clinical_entities(c["text"], use_context_disambiguation=False)
            if e.category == "problem"
        ]
        flt = [
            e.canonical
            for e in agents.extract_clinical_entities(c["text"], use_context_disambiguation=True)
            if e.category == "problem" and not e.negated
        ]
        neg = set(c["expected_negated_terms"])
        naive_fp.append(sum(1 for x in raw if x in neg or x == "common cold"))
        clean_fp.append(sum(1 for x in flt if x in neg or x == "common cold"))
        ids.append(c["case_id"].replace("cabot-", ""))

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2))
    x1 = np.arange(len(clean))
    axes[0].bar(
        x1 - 0.18,
        [m.roc_auc for m in clean],
        width=0.36,
        label="Leak-Free (Admission)",
        color=plotting.PALETTE["blue"],
    )
    axes[0].bar(
        x1 + 0.18,
        [m.roc_auc for m in leaky],
        width=0.36,
        label="Leaky (+ Future time)",
        color=plotting.PALETTE["rose"],
    )
    axes[0].set_xticks(x1, [m.model_name.split(" ")[0] for m in clean])
    axes[0].set_ylim(0.5, 1.0)
    axes[0].set_ylabel("5-Fold Stratified ROC-AUC")
    axes[0].set_title("UCI Heart Failure: Target Leakage Trap")
    axes[0].legend()

    x2 = np.arange(len(ids))
    axes[1].bar(
        x2 - 0.18, naive_fp, width=0.36, label="Naive Keyword NER", color=plotting.PALETTE["rose"]
    )
    axes[1].bar(
        x2 + 0.18,
        clean_fp,
        width=0.36,
        label="NegEx + Polysemy Guard",
        color=plotting.PALETTE["teal"],
    )
    axes[1].set_xticks(x2, ids, rotation=15)
    axes[1].set_ylabel("Negated / Polysemous False Positives")
    axes[1].set_title("Cabot Clinical NER Disambiguation Benchmark")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(OUT_DIR / "04_clinical_ml_and_agents_showcase.png")
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plotting.apply_style()
    fig_01_algebra_and_sql()
    fig_02_graphs_and_networks()
    fig_03_vector_db_and_hybrid_rag()
    fig_04_clinical_ml_and_agents()
    print(f"Generated 4 showcase figures in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
