<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./assets/hero-light.svg">
  <img alt="lab2learn v2.0 — Multi-Paradigm Databases, Knowledge Graphs, DuckDB Vector Search & Neuro-Symbolic AI Laboratory" src="./assets/hero-dark.svg" width="100%">
</picture>

<p align="center">
  <a href="https://github.com/Joao-Pedro-MB/lab2learn/actions/workflows/ci.yml"><img src="https://github.com/Joao-Pedro-MB/lab2learn/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-059669.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.15-3776AB.svg" alt="Python 3.15">
  <img src="https://img.shields.io/badge/Stack-DuckDB%202.0%20%7C%20Polars%202.2%20%7C%20RDFLib%207.6%20%7C%20NetworkX%203.7-7C3AED.svg" alt="2026 Data Stack">
  <img src="https://img.shields.io/badge/Web_Studio-TypeScript%207%20%7C%20Vite%208%20%7C%20Zero_Deps-D97706.svg" alt="TypeScript 7 + Vite 8">
</p>

**A self-contained, 7-pillar Multi-Paradigm Databases, Knowledge Graphs, DuckDB Vector Search, Biomedical Data Science, and Neuro-Symbolic AI Laboratory.**

Originally forked from Prof. André Santanchè's IC-UNICAMP [`santanche/lab2learn`](https://github.com/santanche/lab2learn) coursework and conceptually expanded with neuro-symbolic agent ideas inspired by [`santanche/llm2learn`](https://github.com/santanche/llm2learn), **v2.0** replaces abandoned 2018–2023 runtimes (`BeakerX`, `H2 1.4.197`, `Zorba`, `Weka 3.8`, `Orange .ows`, `Neo4j Sandbox v2`, `Node 10`) with a unified **Python 3.15 + DuckDB 2.0 + TypeScript 7** curriculum featuring **deep 3-layer explanations, real biomedical & urban mobility datasets, 12 pre-executed notebooks, and 36 progressively challenging self-graded exercises**.

---

## How One Real-World Domain Evolves Across 7 Data Paradigms

```mermaid
flowchart LR
  P1["1. Relational Algebra\nσ · π · ⨝ · ▷ · ÷"] --> P2["2. Analytical SQL\nDuckDB 2.0 · Windows · CPM · FAERS"]
  P2 --> P3["3. Semi-Structured\nXML/XSD · DRON · HL7 FHIR R4"]
  P3 --> P4["4. Property Graphs\nCypher · Bipartite · PageRank · Q"]
  P4 --> P5["5. Semantic Web\nRDF/OWL · Entailment · SPARQL 1.1"]
  P5 --> P6["6. Vector DB & Clinical ML\nRotmensch RRF · IVF-Flat · MCAR/MNAR"]
  P6 --> P7["7. Neuro-Symbolic Agents\nText-to-SQL Repair · NegEx · Prolog Pub/Sub"]
```

---

## Visual Tour of the Real-World Labs

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="./assets/figures/01_algebra_and_sql_showcase.png" alt="DuckDB Recursive CPM Schedule and FDA FAERS Pharmacovigilance Safety Signals" width="100%" />
      <p align="center"><sub><strong>Pillars 1–2:</strong> Pure DuckDB recursive Critical Path Method (CPM) scheduling &amp; FDA FAERS pharmacovigilance disproportionality (PRR, ROR, IC).</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="./assets/figures/02_graphs_and_networks_showcase.png" alt="Zachary's Karate Club Louvain Communities and Human Symptoms-Disease Hubs vs Bridges" width="100%" />
      <p align="center"><sub><strong>Pillars 3–4:</strong> Executable Cypher, Zachary's Karate Club Louvain modularity (Q=0.427), &amp; Zhou et al. (2014) Symptoms–Disease bridge discovery.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="./assets/figures/03_vector_db_and_hybrid_rag_showcase.png" alt="IVF-Flat ANN Recall vs Scan Cost and Rotmensch 2D PCA Disease Embedding Space" width="100%" />
      <p align="center"><sub><strong>Pillar 6 (06-dbvec):</strong> Rotmensch et al. (2017) Health KG in DuckDB 2.0 — Hybrid Symbolic+Vector RRF diagnosis &amp; glass-box IVF-Flat Recall@10 curve.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="./assets/figures/04_clinical_ml_and_agents_showcase.png" alt="Heart Failure Target Leakage Illusion and Cabot Clinical NER NegEx + Polysemy Benchmark" width="100%" />
      <p align="center"><sub><strong>Pillars 6–7 (llm2learn Bridge):</strong> Exposing follow-up <code>time</code> target leakage on UCI Heart Failure &amp; eliminating NegEx/polysemy false positives on Cabot clinical cases.</sub></p>
    </td>
  </tr>
</table>

---

## Complete 12-Notebook Curriculum (Pre-Executed, Offline-Ready & 36 Self-Graded Challenges)

Every notebook climbs a **3-Layer Deep Explanation** (*Intuition & Visual Schema → Formal Semantics & Subtle Traps → Production Code & Plots*) followed by **3 Progressive Self-Graded Exercises** (*Tier 1 Warm-Up → Tier 2 Applied Engineering → Tier 3 Boss Challenge*) with deterministic `lab2learn.grading` assertions and collapsible walkthroughs.

| # | Pillar | Notebook | Real-Life Datasets & Engineering Challenges | Launch |
| :-: | :--- | :--- | :--- | :-: |
| **1.1** | Relational Algebra | [ER Modeling (ISA) & Executable Relational Algebra](./notebooks/01_modeling_and_algebra/01_er_modeling_and_relational_algebra.ipynb) | Taxi ISA hierarchy & Antiviral trials: Unicode/ASCII RA AST, exact **Relational Division (`÷`)**, Anti-Join (`▷`), & `π(R∩S) ≠ π(R)∩π(S)` proof | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/lab2learn/blob/master/notebooks/01_modeling_and_algebra/01_er_modeling_and_relational_algebra.ipynb) |
| **1.2** | Relational Algebra | [Multi-Agency Route Reconciliation & Optimizer Laws](./notebooks/01_modeling_and_algebra/02_route_reconciliation_and_optimizer_laws.ipynb) | ARTESP vs. DNIT highway reconciliation (detours vs. segment-order swaps), RA-to-SQL compiler, & 50k-row pushdown benchmark | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/lab2learn/blob/master/notebooks/01_modeling_and_algebra/02_route_reconciliation_and_optimizer_laws.ipynb) |
| **2.1** | Analytical SQL | [Modern SQL: 3-Valued NULL Traps, Windows & EXPLAIN](./notebooks/02_analytical_sql/01_modern_sql_windows_and_null_traps.ipynb) | DuckDB 2.0 `NOT IN` vs. `NOT EXISTS` NULL trap, `QUALIFY` + `DENSE_RANK`, `LAG` intervals, `GROUPING SETS`, & USDA Nutrition shares | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/lab2learn/blob/master/notebooks/02_analytical_sql/01_modern_sql_windows_and_null_traps.ipynb) |
| **2.2** | Analytical SQL | [Recursive SQL: Taxonomies, Routing & Critical Path (CPM)](./notebooks/02_analytical_sql/02_recursive_hierarchies_and_dag_scheduling.ipynb) | `WITH RECURSIVE` arbitrary-depth rollups, cycle-safe highway routing (`NOT list_contains`), & full forward/backward CPM slack analysis | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/lab2learn/blob/master/notebooks/02_analytical_sql/02_recursive_hierarchies_and_dag_scheduling.ipynb) |
| **2.3** | Analytical SQL | [Biomedical SQL: NHANES Polypharmacy & FAERS Signals](./notebooks/02_analytical_sql/03_pharmacovigilance_nhanes_and_faers.ipynb) | Fixes legacy NHANES header drift; denominator traps; FDA FAERS **PRR, ROR (95% CI), & IC** signals + confounding-by-indication detection | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/lab2learn/blob/master/notebooks/02_analytical_sql/03_pharmacovigilance_nhanes_and_faers.ipynb) |
| **3.1** | XML & HL7 FHIR | [XML/XSD/XPath, DRON/PubChem Joins & FHIR R4 Shredding](./notebooks/03_semistructured_xml_fhir/01_xml_xpath_ontologies_and_fhir_shredding.ipynb) | `lxml 6.2` XSD audit, attribute XPath, recursive DRON $\bowtie$ ChEBI joins, & Synthea **HL7 FHIR R4** shredding for 30-day readmissions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/lab2learn/blob/master/notebooks/03_semistructured_xml_fhir/01_xml_xpath_ontologies_and_fhir_shredding.ipynb) |
| **4.1** | Property Graphs | [Property Graphs & Executable Cypher vs. SQL](./notebooks/04_graphs_and_networks/01_property_graphs_cypher_vs_sql.ipynb) | In-process executable **Cypher** (`CREATE`, `MATCH`, `WHERE NOT (...)`): `:SAME_AS` closure & toxicity-avoiding 2-hop drug substitution | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/lab2learn/blob/master/notebooks/04_graphs_and_networks/01_property_graphs_cypher_vs_sql.ipynb) |
| **4.2** | Network Science | [SQL-to-Network, PageRank, Modularity & Null Models](./notebooks/04_graphs_and_networks/02_sql_to_network_and_biomedical_graphs.ipynb) | NHANES Hematology Fishbone projections (`BᵀB` vs. Newman vs. Cosine), exact PageRank, **Zhou et al. (2014)** bridges, & Maslov–Sneppen $z$-scores | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/lab2learn/blob/master/notebooks/04_graphs_and_networks/02_sql_to_network_and_biomedical_graphs.ipynb) |
| **5.1** | Semantic Web | [RDF/OWL Entailment & Offline SPARQL 1.1 Reasoning](./notebooks/05_semantic_web_sparql/01_rdf_ontologies_and_sparql_reasoning.ipynb) | **`RDFLib 7.6`** OWA vs. CWA, `rdfs:subClassOf*` property paths, forward-chaining OWL closure, `FILTER NOT EXISTS`, & `CONSTRUCT` safety rules | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/lab2learn/blob/master/notebooks/05_semantic_web_sparql/01_rdf_ontologies_and_sparql_reasoning.ipynb) |
| **6.1** | Vector Databases | [DuckDB 2.0 Vector Search, Hybrid RRF & IVF-Flat ANN](./notebooks/06_vector_db_and_clinical_ml/01_duckdb_vector_search_and_hybrid_rag.ipynb) | Local **Rotmensch et al. (2017)** Health KG (156 diseases, 330 symptoms, 3,709 edges), `array_cosine_similarity`, RRF fusion, & IVF-Flat sweep | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/lab2learn/blob/master/notebooks/06_vector_db_and_clinical_ml/01_duckdb_vector_search_and_hybrid_rag.ipynb) |
| **6.2** | Clinical ML | [Missing Data (MCAR/MAR/MNAR), Rules & Clinical ML](./notebooks/06_vector_db_and_clinical_ml/02_missing_data_association_rules_and_clinical_ml.ipynb) | Fixes Zombie `kg vs. lb` unit mismatch; IPW/MICE recovery; Apriori Lift/Conviction/Zhang; & **Heart Failure** target-leakage + cost thresholds | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/lab2learn/blob/master/notebooks/06_vector_db_and_clinical_ml/02_missing_data_association_rules_and_clinical_ml.ipynb) |
| **7.1** | Neuro-Symbolic AI | [Self-Correcting Text-to-SQL & Clinical Pub/Sub Agents](./notebooks/07_neuro_symbolic_agents/01_text_to_sql_and_clinical_pubsub_agents.ipynb) | Inspired by `llm2learn`: 4-agent DuckDB self-repair loop + SQL guardrails, **Cabot (1906)** NegEx/polysemy NER, & **Prolog (`\+`) Pub/Sub triage** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/lab2learn/blob/master/notebooks/07_neuro_symbolic_agents/01_text_to_sql_and_clinical_pubsub_agents.ipynb) |

> Need a roadmap or formula cheat-sheet? Open **[`docs/LEARNING_PATH.md`](./docs/LEARNING_PATH.md)** and **[`docs/PARADIGM_COMPENDIUM.md`](./docs/PARADIGM_COMPENDIUM.md)**!

---

## Legacy Bugs & Tool Rot Caught & Modernized (2018–2023 → 2026 Edition)

1. **Dead BeakerX / H2 1.4.197 (`2018`) & Node 10 Stack:** Replaced `%defaultDatasource jdbc:h2:mem:db`, `lib/h2-1.4.197.jar`, `Zorba`, `Weka 3.8.3`, `Orange .ows`, and `Node 10` Dockerfile with **Python 3.15 (`uv`)**, **DuckDB 2.0**, **Polars 2.2**, **lxml 6.2**, **RDFLib 7.6**, **NetworkX 3.7**, **scikit-learn 1.9**, **JupyterLab 4**, and **TypeScript 7 + Vite 8**.
2. **Silent Schema-Drift Crash in NHANES & FAERS CSVs:** Legacy `nhanes-lab-02.ipynb` queried Portuguese headers (`Id, Genero, Idade`) against CSVs migrated to English (`id, gender, age`), while `faers/` mixed `IdPessoa`, `idperson`, and `idPerson`. Harmonized cleanly in `lab2learn.datasets`.
3. **Hidden Unit-Mismatch Bug (`kg` vs. `lb`) in Zombie Missingness Data:** `zombies_survey.csv` stored `weight` in kilograms (mean `72.4 kg`) while `zombies_missing_{mcar,mar,mnar}.csv` stored pounds (mean `159.7 lb` — `2.20462×` larger!), corrupting raw mean-bias comparisons until normalized.
4. **Non-Executable Cypher, SPARQL & External-Only Vector Labs:** Cypher notebooks previously ran under `"kernel": "sql"` pointing to dead `neo4j.com/sandbox-v2`; SPARQL notebooks broke offline; `labs/2026/06-dbvec` had zero local data. All three now run **100% locally and deterministically in milliseconds**.
5. **1.17 GB Repository Working-Tree Bloat:** Non-destructively cleaned duplicated 93 MB CSVs, ZIP archives, `0-byte` SVGs, `3.1 MB babel.min.js` webpage dumps, and `.ipynb_checkpoints` on `HEAD` (preserving full git history) into a crisp **5.3 MB** curated real-world `data/` catalog.

---

## Quickstart (≤ 3 Commands)

### 1. Run the Live 7-Pillar Tour & Full Python Verification
```bash
uv sync --dev
uv run lab2learn tour
uv run pytest -v
```

### 2. Launch JupyterLab Locally (or via Docker)
```bash
uv run jupyter lab          # Native Python 3.15 + DuckDB 2.0
# or:
docker compose up           # Containerized Python 3.15 + JupyterLab 4 on :8888
```

### 3. Launch the Interactive Web Workbench Locally (`web/`)
```bash
cd web && npm install && npm run dev
```
*(Optional: connect Pillar 7's Text-to-SQL agents to a local Ollama model with `agents.OllamaProvider(model="qwen3:4b")`.)*

---

## Repository Structure

```text
├── src/lab2learn/            # Typed Python 3.15 library: algebra, sql_lab, semistructured,
│                             # graphs, semantic, vector_db, clinical_ml, agents, grading, cli
├── notebooks/                # 12 pre-executed, Colab-ready notebooks across 7 pillars (36 exercises)
├── web/                      # TypeScript 7 + Vite 8 + Vitest 5 + Biome 2 Interactive Workbench
├── data/                     # Curated 5.3 MB offline catalog (mobility, nhanes, faers,
│                             # semistructured/FHIR, networks, health_kg, clinical_ml, nutrition)
├── docs/                     # LEARNING_PATH.md & PARADIGM_COMPENDIUM.md
├── scripts/                  # Deterministic notebook builder & showcase figure generator
├── tests/                    # Automated Pytest verification suite (package + all 12 notebooks)
├── assets/                   # Adaptive dark/light hero SVGs & generated high-DPI figures
├── Dockerfile & compose.yaml # Python 3.15 + uv + JupyterLab 4 container setup
└── NOTICE.md & LICENSE       # MIT License (v2.0 code/docs) & full academic dataset citations
```

---

## Attribution & License

- All v2.0 software, notebooks, web workbench, and documentation are released under the **[MIT License](./LICENSE)**.
- Forked from Prof. André Santanchè's IC-UNICAMP [`santanche/lab2learn`](https://github.com/santanche/lab2learn) and conceptually inspired by [`santanche/llm2learn`](https://github.com/santanche/llm2learn). See **[`NOTICE.md`](./NOTICE.md)** for full dataset citations (CDC NHANES, FDA FAERS, Synthea, DRON, PubChem/ChEBI, Zhou et al. 2014, Rotmensch et al. 2017, Chicco & Jurman 2020, and Cabot 1906).
