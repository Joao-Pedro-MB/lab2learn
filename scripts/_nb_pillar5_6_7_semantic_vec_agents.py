"""Pillar 5, 6 & 7 Notebooks: RDF/OWL SPARQL 1.1, DuckDB Vector DB & Hybrid RAG, Clinical ML, and Neuro-Symbolic Agents."""

from __future__ import annotations

from _nb_helpers import bootstrap_cell, build_notebook, code, exercise_cells, header_cell, md
from nbformat import NotebookNode


def nb_09_rdf_ontologies_and_sparql() -> tuple[str, NotebookNode]:
    rel_path = "notebooks/05_semantic_web_sparql/01_rdf_ontologies_and_sparql_reasoning.ipynb"
    cells: list[NotebookNode] = [
        header_cell(
            title="5.1 Semantic Web, RDF/OWL Entailment & SPARQL 1.1 Reasoning",
            pillar="Pillar 5 — Semantic Web & Ontologies",
            rel_path=rel_path,
            legacy_origin="sparql/exercises/lab06-sparql.ipynb (broken %endpoint magic & live HTTP timeouts)",
            read_time="40 min",
            web_tab="graphs",
            summary=(
                "Replaces the broken SPARQL Jupyter magic with **`RDFLib 7.6`** running 100% deterministically offline "
                "over a linked **DRON + ChEBI + MeSH + Literary RDF/OWL Knowledge Graph**. Master **Open-World vs. "
                "Closed-World assumptions**, SPARQL 1.1 `OPTIONAL`, `FILTER NOT EXISTS`, transitive **Property Paths "
                "(`rdfs:subClassOf+`)**, glass-box **RDFS/OWL forward-chaining entailment**, and `CONSTRUCT` graph rules!"
            ),
        ),
        bootstrap_cell(),
        md(
            r"""
## Layer 1 — Open-World Assumption (OWA) vs. SQL's Closed-World Assumption (CWA)

| Concept | Relational SQL (CWA) | Semantic Web / OWL (OWA) |
| :--- | :--- | :--- |
| **Missing Fact** | Assumed **FALSE** (*"not in table = didn't happen"*) | Assumed **UNKNOWN** (*"may exist in another dataset"*) |
| **Schema** | Rigid `CREATE TABLE` upfront | Triples `(subject, predicate, object)` + shared URIs |
| **Inference** | Explicit joins / views only | **Entailment:** `Ibuprofen ∈ NSAID` + `NSAID ⊑ Analgesic` $\implies$ `Ibuprofen ∈ Analgesic` |
| **Negation** | `NOT EXISTS` / `EXCEPT` | `FILTER NOT EXISTS` (scoped closed-world negation-as-failure) |

Watch what happens when we query for `lab:Analgesic` drugs **before** vs. **after** RDFS/OWL closure!
"""
        ),
        code(
            """
from lab2learn import grading, semantic

raw_g = semantic.build_biomedical_rdf_graph(max_dron_nodes=180)
ent_g, n_inferred = semantic.materialize_rdfs_owl_closure(raw_g)
print(f"Raw RDF graph: {len(raw_g)} triples -> After RDFS/OWL closure: {len(ent_g)} triples (+{n_inferred} inferred!)")

q_analgesics = '''
PREFIX lab: <https://lab2learn.org/onto#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT DISTINCT ?drug WHERE {
    ?d a lab:Analgesic ; rdfs:label ?drug .
} ORDER BY ?drug
'''
before = [r["drug"] for r in semantic.sparql_select(raw_g, q_analgesics)]
after = [r["drug"] for r in semantic.sparql_select(ent_g, q_analgesics)]
print("Analgesics BEFORE entailment (misses NSAIDs!):", before)
print("Analgesics AFTER  entailment (includes NSAIDs + owl:sameAs!):", after)

# Alternative without materialization: SPARQL 1.1 Property Paths (`rdf:type/rdfs:subClassOf*`)
q_path = '''
PREFIX lab: <https://lab2learn.org/onto#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT DISTINCT ?drug WHERE {
    ?d a/rdfs:subClassOf* lab:Analgesic ; rdfs:label ?drug .
} ORDER BY ?drug
'''
via_path = [r["drug"] for r in semantic.sparql_select(raw_g, q_path)]
print("Analgesics on RAW graph via SPARQL 1.1 Property Path `a/rdfs:subClassOf*`:", via_path)
"""
        ),
        md("---\n## Progressive Self-Graded Challenges"),
        *exercise_cells(
            tier="Tier 1 (Warm-Up)",
            title="Classic DBpedia Civic Subgraph Offline: Cities with Paris-Born Mayors",
            prompt_md=(
                "Recreate & verify the classic `lab06-sparql` challenge **100% offline** on `raw_g`: find all "
                "`dbo:City` resources whose `dbo:leader` has `dbo:birthPlace dbr:Paris`."
            ),
            solution_code="""
q_cities = '''
PREFIX dbo: <https://dbpedia.org/ontology/>
PREFIX dbr: <https://dbpedia.org/resource/>
SELECT ?city ?mayor WHERE {
    ?city a dbo:City ; dbo:leader ?mayor .
    ?mayor dbo:birthPlace dbr:Paris .
} ORDER BY ?city
'''
city_rows = semantic.sparql_select(raw_g, q_cities)
print("Cities led by a Paris-born mayor:", city_rows)
grading.check_set("5.1-T1", [r["city"] for r in city_rows], ["Lille", "Lyon"])
""",
            walkthrough_md=(
                "Notice Paris itself is excluded because Anne Hidalgo's `dbo:birthPlace` is `San_Fernando`. "
                "Bundling the civic/literary subgraph locally guarantees every exercise runs in `<10 ms` offline "
                "without public DBpedia HTTP 503 outages."
            ),
        ),
        *exercise_cells(
            tier="Tier 2 (Applied Engineering)",
            title="Negation-as-Failure: Analgesics Without Cardiovascular Adverse Events",
            prompt_md=(
                "Using `FILTER NOT EXISTS` on the entailed graph `ent_g`, find all `lab:Analgesic` drugs (excluding "
                "`owl:sameAs` aliases via `FILTER (?d != <https://lab2learn.org/drug/Acetylsalicylic_Acid>)`) that "
                "have **NO** recorded `lab:causesEvent` linking to any `lab:CardiovascularEvent`."
            ),
            solution_code="""
q_safe = '''
PREFIX lab: <https://lab2learn.org/onto#>
SELECT DISTINCT ?d WHERE {
    ?d a lab:Analgesic .
    FILTER (?d != <https://lab2learn.org/drug/Acetylsalicylic_Acid>)
    FILTER NOT EXISTS {
        ?d lab:causesEvent ?ev .
        ?ev a lab:CardiovascularEvent .
    }
} ORDER BY ?d
'''
safe_rows = [r["d"] for r in semantic.sparql_select(ent_g, q_safe)]
print("Analgesics without recorded Cardiovascular adverse events:", safe_rows)
grading.check_set("5.1-T2", safe_rows, ["Acetaminophen", "Aspirin"])
""",
            walkthrough_md=(
                "`FILTER NOT EXISTS` applies scoped Closed-World negation over the RDF dataset: Ibuprofen (MI), "
                "Naproxen (Hypertension), and Celecoxib (MI, Thrombosis) are filtered out, leaving `Acetaminophen` and `Aspirin`."
            ),
        ),
        *exercise_cells(
            tier="Tier 3 (Boss Challenge)",
            title="SPARQL `CONSTRUCT` Materializing High-Risk Bleeding Drug-Interaction Rules",
            prompt_md=(
                "Write a **SPARQL `CONSTRUCT`** query over `ent_g` that infers new triples "
                "`?d1 lab:bleedingInteractionWith ?d2` whenever two distinct drugs are linked via symmetric "
                "`lab:interactsWith` AND **both** cause `mesh:Gastrointestinal_Hemorrhage`!"
            ),
            solution_code="""
q_construct = '''
PREFIX lab: <https://lab2learn.org/onto#>
PREFIX mesh: <https://id.nlm.nih.gov/mesh/>
CONSTRUCT {
    ?d1 lab:bleedingInteractionWith ?d2 .
}
WHERE {
    ?d1 lab:interactsWith ?d2 ;
        lab:causesEvent mesh:Gastrointestinal_Hemorrhage .
    ?d2 lab:causesEvent mesh:Gastrointestinal_Hemorrhage .
    FILTER (STR(?d1) < STR(?d2))
}
'''
inferred_g = ent_g.query(q_construct).graph
pairs = sorted((str(s).rsplit("/", 1)[-1], str(o).rsplit("/", 1)[-1]) for s, _, o in inferred_g)
print("CONSTRUCT-materialized GI bleeding interaction pairs:", pairs)
grading.check_condition(
    "5.1-T3",
    ("Aspirin", "Warfarin") in pairs and ("Ibuprofen", "Warfarin") in pairs,
    f"Materialized {len(pairs)} critical GI-bleeding drug interactions including Aspirin+Warfarin & Ibuprofen+Warfarin",
)
""",
            walkthrough_md=(
                "`CONSTRUCT` transforms RDF graphs into new RDF graphs — the backbone of rule-based clinical decision "
                "support and knowledge-graph enrichment pipelines. Notice how `owl:SymmetricProperty` entailment on "
                "`lab:interactsWith` plus `STR(?d1) < STR(?d2)` produces canonical unordered pairs cleanly."
            ),
        ),
    ]
    return rel_path, build_notebook(cells)


def nb_10_duckdb_vector_db_and_hybrid_rag() -> tuple[str, NotebookNode]:
    rel_path = "notebooks/06_vector_db_and_clinical_ml/01_duckdb_vector_search_and_hybrid_rag.ipynb"
    cells: list[NotebookNode] = [
        header_cell(
            title="6.1 DuckDB 2.0 Vector Search, Hybrid RRF & Glass-Box IVF-Flat ANN Index",
            pillar="Pillar 6 — Vector Databases & Clinical ML",
            rel_path=rel_path,
            legacy_origin="labs/2026/06-dbvec/README.md (external HuggingFace Space -> 100% local DuckDB 2.0)",
            read_time="45 min",
            web_tab="vectordb",
            summary=(
                "Brings `labs/2026/06-dbvec` completely offline inside **DuckDB 2.0** using the real **Rotmensch et al. "
                "(2017) Health Knowledge Graph** (156 diseases, 330 symptoms, 3,709 weighted incidence edges) + shared-space "
                "PPMI-SVD clinical embeddings (`FLOAT[64]`). Master `array_cosine_similarity`, Cosine vs. $L_2$ geometry, "
                "**Hybrid Symbolic + Vector Reciprocal Rank Fusion (RRF)**, and an **IVF-Flat vs. Exact KNN Recall@$k$** lab!"
            ),
        ),
        bootstrap_cell(),
        md(
            r"""
## Layer 1 — The Health Knowledge Graph Vector Schema in DuckDB 2.0

Unlike standalone vector-only stores that lose relational joins, **DuckDB 2.0** stores fixed-length `FLOAT[64]` embeddings directly alongside normalized relational tables:
- `disease(disease_id, name)` — 156 diseases from Beth Israel Deaconess EMRs (Rotmensch et al., 2017)
- `symptom(symptom_id, name)` — 330 clinical symptoms
- `disease_symptom(disease_id, symptom_id, incidence)` — 3,709 empirical conditional incidence weights
- `disease_embedding(disease_id, embedding FLOAT[64])` & `symptom_embedding(symptom_id, embedding FLOAT[64])`

Because all embeddings are **$L_2$-normalized** ($\|\mathbf{u}\|_2 = \|\mathbf{v}\|_2 = 1$), Euclidean distance and Cosine similarity obey the exact geometric identity:
$$\|\mathbf{u} - \mathbf{v}\|_2^2 = 2\big(1 - \cos(\mathbf{u}, \mathbf{v})\big)$$
"""
        ),
        code(
            """
from lab2learn import grading, vector_db

con = vector_db.connect_health_vector_db()
counts = con.execute(
    "SELECT (SELECT COUNT(*) FROM disease), (SELECT COUNT(*) FROM symptom), (SELECT COUNT(*) FROM disease_symptom)"
).fetchone()
print(f"Health KG loaded in DuckDB 2.0: {counts[0]} diseases, {counts[1]} symptoms, {counts[2]} weighted edges.")

# Answers 06-dbvec Q1 & Q2 directly in DuckDB!
sim_close = vector_db.disease_pair_similarity(con, "heart attack", "angina")
sim_far = vector_db.disease_pair_similarity(con, "heart attack", "cataracts")
print(f"Similar pair:    cos('heart attack', 'angina')    = {sim_close:.4f}")
print(f"Dissimilar pair: cos('heart attack', 'cataracts') = {sim_far:.4f}")

print("\\nTop-6 neighbors of 'congestive heart failure' via DuckDB array_cosine_similarity:")
for row in vector_db.similar_diseases(con, "congestive heart failure", top_k=6):
    print(f"  {row['disease']:<36} | cos={row['cosine_similarity']:.4f} | L2={row['l2_distance']:.4f}")
"""
        ),
        md(
            r"""
## Layer 2 — Hybrid Symbolic + Vector Search via Reciprocal Rank Fusion (RRF) & IVF-Flat ANN

Why does **Hybrid Search** beat both pure SQL and pure Vector retrieval?
- **Pure SQL (`WHERE s.name IN (...)`)** is exact on verbatim symptom names but blind to semantic neighbors (*"chest tightness"* vs. *"chest pressure"*).
- **Pure Vector Search** generalizes across latent symptom clusters but can drift toward broad high-degree diseases.
- **Reciprocal Rank Fusion (Cormack et al., 2009)** combines ranks without sensitive score normalization:
$$\text{RRF}(d) = \frac{1 - \alpha}{k + \text{rank}_{\text{symbolic}}(d)} + \frac{\alpha}{k + \text{rank}_{\text{vector}}(d)}$$

And when databases grow to millions of embeddings, brute-force $O(ND)$ scans become too slow — so vector indexes partition space with **Inverted File (IVF-Flat)** Voronoi centroids (`nlist`) and scan only the `nprobe` closest cells, trading a tiny slice of Recall@$k$ for massive speedup!
"""
        ),
        code(
            """
# 1. Hybrid RRF Differential Diagnosis
patient_syms = ["chest pain", "shortness of breath", "chest pressure", "sweating"]
rrf_hits = vector_db.hybrid_rrf_diagnosis(con, patient_syms, top_k=6, alpha_vector=0.45)
print("Hybrid RRF Differential Diagnosis for", patient_syms)
for r in rrf_hits:
    print(f"  {r['disease']:<32} | RRF={r['rrf_score']:.5f} | sym_rk={str(r['symbolic_rank']):>4} | vec_rk={r['vector_rank']:>3} | cos={r['vector_cosine']:.3f}")

# 2. Glass-Box IVF-Flat ANN Recall@10 vs. Scan Fraction Tradeoff Sweep
d_vecs = np.array([r[0] for r in con.execute("SELECT embedding FROM disease_embedding ORDER BY disease_id").fetchall()], dtype=np.float32)
s_vecs = np.array([r[0] for r in con.execute("SELECT embedding FROM symptom_embedding ORDER BY symptom_id").fetchall()], dtype=np.float32)
ivf = vector_db.GlassBoxIVFFlat(nlist=12, seed=42).fit(d_vecs)
sweep = ivf.benchmark_nprobe_sweep(s_vecs[:60], top_k=10, nprobe_values=[1, 2, 3, 4, 6, 8, 12])

fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.9))
axes[0].plot([b.candidate_fraction * 100 for b in sweep], [b.recall_at_k * 100 for b in sweep], marker="o", linewidth=2.2, color="#2563EB")
for b in sweep:
    axes[0].annotate(f"p={b.nprobe}", (b.candidate_fraction * 100, b.recall_at_k * 100), xytext=(4, -10), textcoords="offset points", fontsize=8)
axes[0].set_xlabel("% of Vectors Scanned (Cost)")
axes[0].set_ylabel("Recall@10 (%)")
axes[0].set_title("IVF-Flat ANN Tradeoff: Recall@10 vs. Scan Budget")

# 2D PCA map of selected disease clusters
u_pca, s_pca, _ = np.linalg.svd(d_vecs - d_vecs.mean(axis=0), full_matrices=False)
coords = u_pca[:, :2] * s_pca[:2]
dnames = [r[0] for r in con.execute("SELECT name FROM disease ORDER BY disease_id").fetchall()]
axes[1].scatter(coords[:, 0], coords[:, 1], alpha=0.35, s=20, color="#64748B")
highlights = ["heart attack", "angina", "congestive heart failure", "asthma", "pneumonia", "migraine", "urinary tract infection", "cirrhosis of the liver"]
for h in highlights:
    if h in dnames:
        i = dnames.index(h)
        axes[1].scatter(coords[i, 0], coords[i, 1], s=55, color="#E11D48")
        axes[1].annotate(h, (coords[i, 0], coords[i, 1]), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
axes[1].set_title("2D PCA Projection of Rotmensch Disease Embeddings")
axes[1].set_xlabel("PC1")
axes[1].set_ylabel("PC2")
plt.tight_layout()
plt.show()
"""
        ),
        md("---\n## Progressive Self-Graded Challenges"),
        *exercise_cells(
            tier="Tier 1 (Warm-Up)",
            title="Verify the Exact Unit-Sphere Identity between Cosine & Euclidean Distance",
            prompt_md=(
                "Write a DuckDB SQL query over `disease_embedding` comparing `array_distance(a, b)^2` against "
                "`2 * (1 - array_cosine_similarity(a, b))` across 100 disease pairs, verifying the maximum absolute "
                "numerical difference is `< 1e-5`."
            ),
            solution_code="""
id_err = con.execute(
    '''
    SELECT MAX(ABS(POWER(array_distance(a.embedding, b.embedding), 2) - 2.0 * (1.0 - array_cosine_similarity(a.embedding, b.embedding))))
    FROM disease_embedding a
    JOIN disease_embedding b ON a.disease_id < b.disease_id
    WHERE a.disease_id <= 15 AND b.disease_id <= 15
    '''
).fetchone()[0]
print(f"Max |L2^2 - 2*(1 - cos)| across 105 pairs: {id_err:.2e}")
grading.check_condition("6.1-T1", id_err < 1e-5, f"Exact unit-sphere L2/Cosine identity verified (err={id_err:.2e})")
""",
            walkthrough_md=(
                "Because `compute_ppmi_svd_embeddings` L2-normalizes every embedding onto the unit hypersphere $S^{63}$, "
                "minimizing $L_2$ distance, maximizing dot product, and maximizing cosine similarity induce the **exact "
                "same** nearest-neighbor ranking!"
            ),
        ),
        *exercise_cells(
            tier="Tier 2 (Applied Engineering)",
            title="Multi-Symptom Hybrid RRF Diagnosis for Biliary & Urinary Presentations",
            prompt_md=(
                "Run `vector_db.hybrid_rrf_diagnosis` on two distinct clinical presentations and confirm the true "
                "target appears in the **top 3**:\n"
                "1. Urinary: `['blood in urine', 'pain during urination', 'fever', 'flank pain']` → `'urinary tract infection'`\n"
                "2. Respiratory: `['wheezing', 'shortness of breath', 'coughing', 'chest tightness']` → `'asthma'`"
            ),
            solution_code="""
uti_top3 = [r["disease"] for r in vector_db.hybrid_rrf_diagnosis(con, ["blood in urine", "pain during urination", "fever", "flank pain"], top_k=3)]
asthma_top3 = [r["disease"] for r in vector_db.hybrid_rrf_diagnosis(con, ["wheezing", "shortness of breath", "coughing", "chest tightness"], top_k=3)]
print("Urinary top-3:", uti_top3)
print("Respiratory top-3:", asthma_top3)
grading.check_condition("6.1-T2a", "urinary tract infection" in uti_top3, f"UTI ranked in top-3: {uti_top3}")
grading.check_condition("6.1-T2b", "asthma" in asthma_top3, f"Asthma ranked in top-3: {asthma_top3}")
""",
            walkthrough_md=(
                "Notice how IDF-weighting suppresses ubiquitous symptoms like `fever` or `pain` while amplifying "
                "high-specificity clinical signals like `pain during urination` and `wheezing`."
            ),
        ),
        *exercise_cells(
            tier="Tier 3 (Boss Challenge)",
            title="Find the Optimal IVF-Flat `nprobe` Achieving ≥ 90% Recall@10 Under 55% Scan Budget",
            prompt_md=(
                "Inspect the `sweep` benchmark results from `GlassBoxIVFFlat(nlist=12)` above. Identify the smallest "
                "`nprobe` achieving `recall_at_k >= 0.90` AND prove that `nprobe = nlist` recovers **100.0% exact recall**."
            ),
            solution_code="""
best_90 = min((b for b in sweep if b.recall_at_k >= 0.90), key=lambda b: b.nprobe)
exact_row = [b for b in sweep if b.nprobe == 12][0]
print(f"Smallest nprobe with Recall@10 >= 90%: nprobe={best_90.nprobe} (recall={best_90.recall_at_k:.3f}, scan={best_90.candidate_fraction:.1%})")
print(f"Full scan nprobe=12 recall: {exact_row.recall_at_k:.4f}")
grading.check_condition("6.1-T3a", best_90.recall_at_k >= 0.90 and best_90.nprobe < 12, f"nprobe={best_90.nprobe} beats brute-force scan")
grading.check_scalar("6.1-T3b", exact_row.recall_at_k, 1.0, atol=1e-6)
""",
            walkthrough_md=(
                "Probing roughly half the Voronoi partitions already captures >90% of true top-10 neighbors while "
                "skipping nearly half of all distance computations — the exact principle behind FAISS `IndexIVFFlat` "
                "and PostgreSQL `pgvector` IVFFlat indexes."
            ),
        ),
    ]
    return rel_path, build_notebook(cells)


def nb_11_missing_data_rules_and_clinical_ml() -> tuple[str, NotebookNode]:
    rel_path = "notebooks/06_vector_db_and_clinical_ml/02_missing_data_association_rules_and_clinical_ml.ipynb"
    cells: list[NotebookNode] = [
        header_cell(
            title="6.2 Missing Data (MCAR/MAR/MNAR), Association Rules & Leak-Free Clinical ML",
            pillar="Pillar 6 — Vector Databases & Clinical ML",
            rel_path=rel_path,
            legacy_origin="machine-learning/ (Weka 3.8.3 / Orange .ows) + transformation/missing + Heart Failure UCI",
            read_time="45 min",
            web_tab="agents",
            summary=(
                "Replaces desktop Weka/Orange workflows with reproducible **scikit-learn 1.9** & statistical forensics: "
                "(1) prove and recover **MCAR vs. MAR vs. MNAR** bias on `zombies-survey-missing` using Complete-Case, "
                "Mean Imputation, **Inverse Probability Weighting (IPW)**, and **Iterative MICE**; (2) mine **Apriori "
                "Association Rules** with **Lift, Conviction & Zhang's Metric**; and (3) expose **temporal target leakage** "
                "on **UCI Heart Failure (Chicco & Jurman, 2020)** while optimizing cost-sensitive triage thresholds!"
            ),
        ),
        bootstrap_cell(),
        md(
            r"""
## Layer 1 — Rubin's Missing Data Taxonomy: MCAR vs. MAR vs. MNAR

Let $R \in \{0, 1\}$ indicate whether target variable $Y$ is missing, and $X$ be fully observed covariates:
1. **MCAR** (*Missing Completely At Random*): $P(R = 1 \mid X, Y) = P(R = 1)$. Complete-case means are unbiased, and a classifier predicting $R$ from $X$ gets **ROC-AUC $\approx 0.50$**.
2. **MAR** (*Missing At Random*): $P(R = 1 \mid X, Y) = P(R = 1 \mid X)$. Complete-case analysis is **biased**, **missingness AUC $\gg 0.50$**, and **IPW / MICE** recover unbiased estimates!
3. **MNAR** (*Missing Not At Random*): $P(R = 1 \mid X, Y)$ depends directly on the *unobserved value $Y$ itself* (e.g., sicker patients drop out) — no purely observed-data imputer can eliminate bias without external domain assumptions!

Watch this theory come alive on `data/clinical_ml/zombies_missing_{mcar,mar,mnar}.csv`!
"""
        ),
        code(
            """
from lab2learn import clinical_ml, datasets, grading

zdfs = datasets.load_zombie_missing()
complete_df = zdfs["complete"]

# Each benchmark file injects missingness on its designated clinical variable:
#   - MCAR -> `weight` (random dropout)
#   - MAR  -> `gbc` (missingness driven by observed covariates like height/weight)
#   - MNAR -> `weight` (missingness driven by unobserved weight itself)
specs = [
    ("mcar", "weight", ["height", "gbc", "gs", "pbc", "sp"]),
    ("mar", "gbc", ["height", "weight"]),
    ("mnar", "weight", ["height", "gbc", "gs", "pbc", "sp"]),
]

reports = []
for mech, tcol, covs in specs:
    rep = clinical_ml.evaluate_missingness_recovery(complete_df, zdfs[mech], tcol, covs, f"{mech.upper()} ({tcol})")
    reports.append(rep)
    print(
        f"[{rep.mechanism:<13s}] miss={rep.missing_rate:5.1%} | R-predict AUC={rep.missingness_auc:.3f} | "
        f"true={rep.true_mean:.2f} | CC={rep.complete_case_mean:.2f} | IPW={rep.ipw_mean:.2f} | MICE={rep.mice_mean:.2f} | "
        f"std(mean_imp)={rep.mean_imputed_std:.2f} vs true_std={rep.true_std:.2f}"
    )
"""
        ),
        md(
            r"""
## Layer 2 — Association Rules (Why High Confidence Can Lie!) & Heart Failure Target Leakage

1. **Association Rule Delusion:** On the Zombie diagnostic dataset, if a symptom occurs in 80% of all patients, then *any* random antecedent has `Confidence ≈ 0.80` even when `Lift < 1.0` (negative association!). Always inspect **Lift**, **Conviction**, and **Zhang's Metric** $\in [-1, +1]$.
2. **Clinical ML Leakage Trap (UCI Heart Failure — Chicco & Jurman, 2020):** The dataset includes a `time` column (days until death or censoring). Including `time` makes cross-validated ROC-AUC soar to `~0.90` — **completely bogus for hospital admission triage** because you don't know future follow-up duration on Day 0!
"""
        ),
        code(
            """
import csv

# 1. Apriori Association Rules on Zombie Health symptoms -> diagnosis
txs = []
with datasets.data_path("clinical_ml", "zombie_symptoms_diagnostic.csv").open(encoding="utf-8") as f:
    for row in csv.DictReader(f):
        basket = {f"{k}=true" for k, v in row.items() if k not in ("diagnostic", "has_disease") and v.strip() == "t"}
        basket.add(f"dx:{row['diagnostic'].strip()}")
        txs.append(basket)

rules = clinical_ml.mine_association_rules(txs, min_support=0.10, min_confidence=0.60, max_itemset_len=3)
dx_rules = [r for r in rules if len(r.consequent) == 1 and r.consequent[0].startswith("dx:")]
print("Top Zombie Diagnostic Association Rules (sorted by Lift):")
for r in dx_rules[:6]:
    print(f"  {list(r.antecedent)} => {r.consequent[0]:<24} | sup={r.support:.2f} | conf={r.confidence:.2f} | lift={r.lift:.2f} | zhang={r.zhang:+.2f}")

# 2. Heart Failure Leak-Free vs. Leaky `time` Benchmark
hf_df = datasets.load_heart_failure()
clean_models = clinical_ml.benchmark_heart_failure_models(hf_df, include_leaky_time=False, fn_cost=5.0, fp_cost=1.0)
leaky_models = clinical_ml.benchmark_heart_failure_models(hf_df, include_leaky_time=True, fn_cost=5.0, fp_cost=1.0)
print("\\nUCI Heart Failure (Admission Biomarkers ONLY — Leak-Free, FN cost = 5x FP):")
for m in clean_models:
    print(f"  {m.model_name:<25} | AUC={m.roc_auc:.3f} | PR-AUC={m.pr_auc:.3f} | Brier={m.brier_score:.3f} | opt_t={m.optimal_threshold:.2f} (sens={m.sensitivity_at_opt:.2f}, spec={m.specificity_at_opt:.2f})")

fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.9))
x_pos = np.arange(len(clean_models))
axes[0].bar(x_pos - 0.18, [m.roc_auc for m in clean_models], width=0.36, label="Leak-Free (Admission Only)", color="#2563EB")
axes[0].bar(x_pos + 0.18, [m.roc_auc for m in leaky_models], width=0.36, label="Leaky (+ Future `time`)", color="#E11D48", alpha=0.85)
axes[0].set_xticks(x_pos, [m.model_name.split(" ")[0] for m in clean_models])
axes[0].set_ylim(0.5, 1.0)
axes[0].set_ylabel("5-Fold Stratified ROC-AUC")
axes[0].set_title("Temporal Target Leakage Illusion on Heart Failure")
axes[0].legend()

mechs = [r.mechanism for r in reports]
biases_cc = [100.0 * abs(r.complete_case_mean - r.true_mean) / abs(r.true_mean) for r in reports]
biases_mice = [100.0 * abs(r.mice_mean - r.true_mean) / abs(r.true_mean) for r in reports]
xm = np.arange(len(mechs))
axes[1].bar(xm - 0.18, biases_cc, width=0.36, label="Complete-Case |Bias|", color="#D97706")
axes[1].bar(xm + 0.18, biases_mice, width=0.36, label="Iterative MICE |Bias|", color="#0D9488")
axes[1].set_xticks(xm, mechs)
axes[1].set_ylabel("Relative Mean Estimation Error (%)")
axes[1].set_title("Relative Mean Error Across MCAR / MAR / MNAR")
axes[1].legend()
plt.tight_layout()
plt.show()
"""
        ),
        md("---\n## Progressive Self-Graded Challenges"),
        *exercise_cells(
            tier="Tier 1 (Warm-Up)",
            title="Prove Naive Mean Imputation Artificially Collapses Variance",
            prompt_md=(
                "Across all three missingness reports (`MCAR`, `MAR`, `MNAR`), verify that naive mean imputation "
                "strictly underestimates the true population standard deviation (`mean_imputed_std < true_std`)!"
            ),
            solution_code="""
all_shrunk = all(r.mean_imputed_std < r.true_std for r in reports)
shrink_ratios = {r.mechanism: round(r.mean_imputed_std / r.true_std, 3) for r in reports}
print("Std-dev shrinkage ratios under naive mean imputation:", shrink_ratios)
grading.check_condition("6.2-T1", all_shrunk, f"Mean imputation artificially shrank variance in all 3 mechanisms: {shrink_ratios}")
""",
            walkthrough_md=(
                "Replacing missing values with a single constant adds zero variance (`(x - mean)^2 = 0`) while increasing "
                "the sample size denominator `N`, biasing standard errors downward and producing overconfident p-values!"
            ),
        ),
        *exercise_cells(
            tier="Tier 2 (Applied Engineering)",
            title="Filter True Causal-Candidate Association Rules (`Lift > 2.0` & `Zhang > 0.6`)",
            prompt_md=(
                "Filter `dx_rules` mined from `zombie_symptoms_diagnostic.csv` to keep only strong diagnostic rules with "
                "`lift >= 2.0` and `zhang >= 0.60`, and inspect which symptom combinations cleanly separate "
                "`bacterial_infection`, `viral_infection`, and `bite_deficit`."
            ),
            solution_code="""
strong_dx = [r for r in dx_rules if r.lift >= 2.0 and r.zhang >= 0.60]
covered_dx = {r.consequent[0] for r in strong_dx}
print(f"Strong rules found: {len(strong_dx)} covering diagnoses: {sorted(covered_dx)}")
grading.check_condition("6.2-T2", len(strong_dx) >= 3 and len(covered_dx) >= 2, f"Found {len(strong_dx)} high-Lift/high-Zhang diagnostic rules")
""",
            walkthrough_md=(
                "Zhang's metric lies in `[-1, +1]` (0 = independence, +1 = perfect positive association, -1 = mutual "
                "exclusion), complementing Lift by remaining symmetric and bounded even when consequents are rare."
            ),
        ),
        *exercise_cells(
            tier="Tier 3 (Boss Challenge)",
            title="Quantify Leakage Inflation & Cost-Sensitive Clinical Threshold Shift",
            prompt_md=(
                "On the UCI Heart Failure benchmark (`fn_cost = 5.0`, `fp_cost = 1.0` — missing a fatal deterioration "
                "costs 5× more than an unnecessary ICU alert):\n"
                "1. Measure the average ROC-AUC inflation caused by leaking follow-up `time`, and\n"
                "2. Verify that every leak-free model's cost-optimal triage threshold shifts strictly **below 0.50**!"
            ),
            solution_code="""
avg_clean = float(np.mean([m.roc_auc for m in clean_models]))
avg_leaky = float(np.mean([m.roc_auc for m in leaky_models]))
inflation = avg_leaky - avg_clean
all_shifted = all(m.optimal_threshold < 0.50 for m in clean_models)
print(f"Average ROC-AUC: leak-free={avg_clean:.3f} vs leaky={avg_leaky:.3f} (artificial inflation=+{inflation:.3f})")
print("Cost-optimal thresholds (FN=5x FP):", {m.model_name: m.optimal_threshold for m in clean_models})
grading.check_condition("6.2-T3a", inflation > 0.08, f"Leaking `time` inflated AUC by +{inflation:.3f}")
grading.check_condition("6.2-T3b", all_shifted, "Asymmetric clinical cost shifts all optimal triage thresholds below 0.50")
""",
            walkthrough_md=(
                "By Bayes decision theory, when $C_{\\text{FN}} = 5\\, C_{\\text{FP}}$, the optimal decision threshold for "
                "a well-calibrated probability model is $t^* = \\frac{C_{\\text{FP}}}{C_{\\text{FP}} + C_{\\text{FN}}} = \\frac{1}{6} \\approx 0.17$, "
                "far below scikit-learn's default `0.50` cutoff!"
            ),
        ),
    ]
    return rel_path, build_notebook(cells)


def nb_12_neuro_symbolic_agents() -> tuple[str, NotebookNode]:
    rel_path = "notebooks/07_neuro_symbolic_agents/01_text_to_sql_and_clinical_pubsub_agents.ipynb"
    cells: list[NotebookNode] = [
        header_cell(
            title="7.1 Neuro-Symbolic AI: Self-Correcting Text-to-SQL & Clinical Pub/Sub Agents",
            pillar="Pillar 7 — Neuro-Symbolic AI & Multi-Agent Data Systems",
            rel_path=rel_path,
            legacy_origin="Inspired by santanche/llm2learn (agents/01..08, ner/, cabot) — 100% clean-room Python 3.15",
            read_time="45 min",
            web_tab="agents",
            summary=(
                "Brings every pillar together into modern **Neuro-Symbolic Multi-Agent Architectures**: "
                "(1) a **4-Agent Self-Correcting Text-to-SQL Loop** (`SchemaPruner -> SQLGenerator -> "
                "ReadOnlySafetyGuardrail + DuckDBExecutor -> SemanticVerifier`) with live self-repair on schema errors; "
                "(2) **Clinical NER Disambiguation** solving **NegEx negation** (*'no sugar, no albumen'*) and "
                "**environmental polysemy** (*'room was cold overnight'*) on **Richard Cabot (1906)** cases; and "
                "(3) a **Typed Pub/Sub Event Bus** combining a **Stratified Datalog/Prolog Horn Reasoner (`\\+`)** "
                "with the **DuckDB Vector Health Knowledge Graph**! Runs 100% offline AND swaps to local **Ollama** in 1 line."
            ),
        ),
        bootstrap_cell(),
        md(
            """
## Layer 1 — Self-Correcting Multi-Agent Text-to-SQL with Read-Only Guardrails

Single-shot LLM Text-to-SQL fails in production for two reasons:
1. **Schema Hallucination:** Small local models invent plausible column names (`s.symptom_name` instead of `s.name`).
2. **Unsafe Execution:** Unchecked SQL generation invites destructive statements (`DROP TABLE`, `; DELETE FROM ...`).

Our 4-agent loop (`lab2learn.agents.run_text_to_sql_pipeline`) runs a **Read-Only Safety Guardrail** before every execution and feeds real **DuckDB `BinderError` diagnostics** back to `SQLGenerator` on retry — turning a failed Attempt 1 into a verified Attempt 2!
*(Swap `DeterministicLabProvider()` for `agents.OllamaProvider(model='qwen3:4b')` anytime to drive this exact pipeline with a local Ollama server!)*
"""
        ),
        code(
            """
from lab2learn import agents, datasets, grading, vector_db

hdb = vector_db.connect_health_vector_db()

# 1. Watch Attempt 1 fail on hallucinated `s.symptom_name` and self-repair on Attempt 2!
res = agents.run_text_to_sql_pipeline(
    hdb,
    "What are the top symptoms of common cold?",
    provider=agents.DeterministicLabProvider(inject_first_attempt_fault=True),
)
print(f"Succeeded={res.succeeded} in {res.attempts} attempts | SQL: {res.final_sql}")
print("Audit Trace:")
for step in res.trace:
    print(f"  [Attempt {step.attempt}] {step.agent:<18} ({step.status:>4}): {step.content[:95]}")
print("\\nVerified DuckDB Results:", res.rows)

# 2. Verify SQL Injection & Destructive DDL Guardrails
for attack in [
    "DROP TABLE disease",
    "SELECT * FROM disease; DELETE FROM symptom",
    "COPY disease TO '/tmp/leak.csv'",
]:
    ok, msg = agents.validate_readonly_sql(attack)
    print(f"Guardrail on `{attack}` -> allowed={ok} ({msg})")
"""
        ),
        md(
            """
## Layer 2 — Clinical NER (NegEx + Polysemy) + Stratified Prolog (`\\+`) + Pub/Sub Triage

Why can't you just feed raw clinical notes into a Vector Database?
- **Negation Trap (Cabot Case #1):** *"Urine shows **no sugar** and **no albumen**. **No fever**, **no chest pain**."* Naive keyword NER extracts `fever` and `chest pain` as *active symptoms*, completely corrupting the differential diagnosis!
- **Polysemy Trap (Case #3):** *"The hospital ward room was **cold** overnight..."* Naive NER flags `common cold`!
- **Symbolic Safety Rules (`LogicEngine`):** Vector similarity is probabilistic — clinical safety checks (like **GI Bleeding Emergency**, **Sepsis Red Flag**, or **NSAID Contraindication in Heart Failure** using stratified negation-as-failure `\\+`) MUST be **100% deterministic and auditable**!
"""
        ),
        code(
            """
cases = datasets.load_cabot_cases()

# Compare Naive NER vs. Context-Aware (NegEx + Polysemy) NER across all 6 clinical vignettes
naive_fp_counts = []
clean_fp_counts = []
case_ids = []

for case in cases:
    naive_ents = [e.canonical for e in agents.extract_clinical_entities(case["text"], use_context_disambiguation=False) if e.category == "problem"]
    clean_ents = [e.canonical for e in agents.extract_clinical_entities(case["text"], use_context_disambiguation=True) if e.category == "problem" and not e.negated]
    neg_gold = set(case["expected_negated_terms"])
    naive_fp = sum(1 for x in naive_ents if x in neg_gold or x == "common cold")
    clean_fp = sum(1 for x in clean_ents if x in neg_gold or x == "common cold")
    naive_fp_counts.append(naive_fp)
    clean_fp_counts.append(clean_fp)
    case_ids.append(case["case_id"])

    report = agents.run_clinical_pubsub_triage(case["case_id"], case["text"], hdb, top_k=3)
    top_dx = [d["disease"] for d in report.differential_diagnosis]
    print(f"[{case['case_id']}] alerts={report.symbolic_alerts} | negated={report.negated_terms[:3]} | top3_dx={top_dx}")

fig, ax = plt.subplots(figsize=(8.6, 3.6))
x = np.arange(len(case_ids))
ax.bar(x - 0.18, naive_fp_counts, width=0.36, label="Naive Keyword NER (False Positives)", color="#E11D48")
ax.bar(x + 0.18, clean_fp_counts, width=0.36, label="NegEx + Polysemy Guard (False Positives)", color="#0D9488")
ax.set_xticks(x, case_ids, rotation=15)
ax.set_ylabel("Negated / Polysemous False Positives")
ax.set_title("Eliminating Clinical NER False Positives on Cabot & Triage Vignettes")
ax.legend()
plt.tight_layout()
plt.show()
"""
        ),
        md("---\n## Progressive Self-Graded Challenges"),
        *exercise_cells(
            tier="Tier 1 (Warm-Up)",
            title="Stratified Prolog Negation-as-Failure (`\\+`) on Gram-Negative Bacteria",
            prompt_md=(
                "Recreate & verify the microbiology Prolog rule from `llm2learn` using `agents.LogicEngine`:\n"
                "- Facts: `bacteria(v_cholerae). bacteria(e_coli). bacteria(b_anthracis). bacteria(c_difficile).`\n"
                "- Facts: `gram_positive(b_anthracis). gram_positive(c_difficile).`\n"
                "- Rule: `gram_negative(B) :- bacteria(B), \\+ gram_positive(B).`\n"
                "Query `gram_negative(X).` and verify the exact 2 solutions!"
            ),
            solution_code="""
eng = agents.LogicEngine()
eng.load_program(
    '''
    bacteria(v_cholerae).
    bacteria(e_coli).
    bacteria(b_anthracis).
    bacteria(c_difficile).
    gram_positive(b_anthracis).
    gram_positive(c_difficile).
    gram_negative(B) :- bacteria(B), \\+ gram_positive(B).
    '''
)
sols = [s["X"] for s in eng.query("gram_negative(X).")]
print("Inferred gram-negative bacteria:", sols)
grading.check_set("7.1-T1", sols, ["e_coli", "v_cholerae"])
""",
            walkthrough_md=(
                "Because `gram_negative` depends negatively on `gram_positive`, **stratified evaluation** computes all "
                "positive predicates first (`bacteria`, `gram_positive`) before evaluating `\\+ gram_positive(B)` — "
                "guaranteeing a unique minimal Herbrand model!"
            ),
        ),
        *exercise_cells(
            tier="Tier 2 (Applied Engineering)",
            title="Solve the Environmental Polysemy & Negation Benchmark (`cabot-polysemy-03`)",
            prompt_md=(
                "Run `agents.run_clinical_pubsub_triage` on Case #3 (`cabot-polysemy-03`: *'The hospital ward room was "
                "cold overnight...'*) and verify:\n"
                "1. `'common cold'` is **NOT** extracted as an affirmed symptom,\n"
                "2. All 4 denied symptoms (`fever`, `sore throat`, `coughing`, `shortness of breath`) are flagged as **negated**, and\n"
                "3. The symbolic Prolog agent emits `['routine_outpatient']` (zero false emergency alarms)!"
            ),
            solution_code="""
case3 = [c for c in cases if c["case_id"] == "cabot-polysemy-03"][0]
rep3 = agents.run_clinical_pubsub_triage(case3["case_id"], case3["text"], hdb, top_k=3)
print("Case 3 Affirmed:", rep3.affirmed_symptoms)
print("Case 3 Negated: ", rep3.negated_terms)
print("Case 3 Alerts:  ", rep3.symbolic_alerts)
grading.check_condition("7.1-T2a", "common cold" not in rep3.affirmed_symptoms, "Environmental 'cold room' filtered cleanly")
grading.check_set("7.1-T2b", rep3.affirmed_symptoms, ["headache"])
grading.check_set("7.1-T2c", rep3.symbolic_alerts, ["routine_outpatient"])
""",
            walkthrough_md=(
                "This test mirrors the exact polysemy bug demonstrated in `llm2learn/ner/01-simple/ner_comparison.py`: "
                "lexical matchers confuse ambient temperature with viral URI unless contextual disambiguation is applied."
            ),
        ),
        *exercise_cells(
            tier="Tier 3 (Boss Challenge)",
            title="End-to-End Neuro-Symbolic Safety Catch: NSAID Contraindication in Heart Failure",
            prompt_md=(
                "Run the full Pub/Sub pipeline on Case #2 (`cabot-1906-02` — 64yo with exertional shortness of breath, "
                "leg swelling, reduced EF, currently prescribed **ibuprofen**), AND run the self-correcting Text-to-SQL "
                "agent on the Taxi database for `'Which clients have never taken a corrida?'`. Verify BOTH:\n"
                "1. Case #2 fires `'nsaid_contraindication'` and ranks `'congestive heart failure'` in the top 5, and\n"
                "2. Text-to-SQL catches the hallucinated `corridas` table on Attempt 1 and returns `Melissa` (`1888`) on Attempt 2!"
            ),
            solution_code="""
case2 = [c for c in cases if c["case_id"] == "cabot-1906-02"][0]
rep2 = agents.run_clinical_pubsub_triage(case2["case_id"], case2["text"], hdb, top_k=5)
top5_dx2 = [d["disease"] for d in rep2.differential_diagnosis]
print("Case 2 symbolic alerts:", rep2.symbolic_alerts)
print("Case 2 top-5 hybrid RRF differential:", top5_dx2)

mob_con = datasets.connect_mobility_duckdb()
taxi_agent_res = agents.run_text_to_sql_pipeline(
    mob_con,
    "Which clients have never taken a corrida?",
    provider=agents.DeterministicLabProvider(inject_first_attempt_fault=True),
)
print(f"Taxi Text-to-SQL repaired in {taxi_agent_res.attempts} attempts -> {taxi_agent_res.rows}")

grading.check_condition("7.1-T3a", "nsaid_contraindication" in rep2.symbolic_alerts, "Prolog caught NSAID contraindication in HF!")
grading.check_condition("7.1-T3b", "congestive heart failure" in top5_dx2, f"CHF ranked in top-5: {top5_dx2}")
grading.check_condition(
    "7.1-T3c",
    taxi_agent_res.succeeded and taxi_agent_res.attempts == 2 and any(r[1] == "Melissa" for r in taxi_agent_res.rows),
    "Multi-agent Text-to-SQL caught `corridas` typo on Attempt 1 and returned Melissa on Attempt 2!",
)
""",
            walkthrough_md=(
                "Combining **neural/vector recall** (DuckDB Health KG embeddings surfacing CHF) with **exact symbolic "
                "constraints** (Prolog catching ibuprofen contraindication in fluid-overloaded HF while allowing low-dose "
                "aspirin in ACS via `\\+ taking_drug(aspirin)`) delivers explainable, auditable clinical AI."
            ),
        ),
    ]
    return rel_path, build_notebook(cells)
