# `lab2learn` v2.0 — Learning Path & Legacy Cross-Reference

Whether you are taking an undergraduate Databases course (**UNICAMP MC536 / MO410**), sharpening production analytics engineering, or building biomedical neuro-symbolic AI systems, pick the track that matches your goal.

---

## Track A — Foundations to Production Analytical SQL (~3 hours)
1. **[1.1 ER Modeling (ISA) & Executable Relational Algebra](../notebooks/01_modeling_and_algebra/01_er_modeling_and_relational_algebra.ipynb)** — Master set semantics, Anti-Joins (`▷`), Relational Division (`÷`), and why $\pi(R \cap S) \neq \pi(R) \cap \pi(S)$.
2. **[1.2 Route Reconciliation & Query Optimizer Laws](../notebooks/01_modeling_and_algebra/02_route_reconciliation_and_optimizer_laws.ipynb)** — Audit ARTESP vs. DNIT highway routes and prove selection-pushdown speedup.
3. **[2.1 Modern SQL: 3-Valued NULL Traps & Windows](../notebooks/02_analytical_sql/01_modern_sql_windows_and_null_traps.ipynb)** — Beat `NOT IN` `NULL` bugs, master `QUALIFY`, `LAG`, rolling frames, and `GROUPING SETS`.
4. **[2.2 Recursive SQL: Taxonomies, Routing & CPM](../notebooks/02_analytical_sql/02_recursive_hierarchies_and_dag_scheduling.ipynb)** — `WITH RECURSIVE` trees, cycle-safe routing, and forward/backward Critical Path Method scheduling.
5. **[2.3 Biomedical SQL: NHANES & FAERS Signals](../notebooks/02_analytical_sql/03_pharmacovigilance_nhanes_and_faers.ipynb)** — Cohort denominators, Lift, PRR/ROR/IC safety signals, and confounding-by-indication.

## Track B — Interoperability, Graphs & Semantic Web (~2.5 hours)
1. **[3.1 XML/XSD/XPath, DRON & HL7 FHIR R4 Shredding](../notebooks/03_semistructured_xml_fhir/01_xml_xpath_ontologies_and_fhir_shredding.ipynb)** — XSD validation, reverse XPath axes, and FHIR R4 bundle normalization.
2. **[4.1 Property Graphs & Executable Cypher vs. SQL](../notebooks/04_graphs_and_networks/01_property_graphs_cypher_vs_sql.ipynb)** — Pattern matching, `:SAME_AS` equivalence, and toxicity-avoiding drug substitution.
3. **[4.2 SQL-to-Network, PageRank & Null Models](../notebooks/04_graphs_and_networks/02_sql_to_network_and_biomedical_graphs.ipynb)** — Bipartite projections (`BᵀB` vs. Newman vs. Cosine), bridge diseases, and Maslov–Sneppen $z$-scores.
4. **[5.1 RDF/OWL Entailment & Offline SPARQL 1.1](../notebooks/05_semantic_web_sparql/01_rdf_ontologies_and_sparql_reasoning.ipynb)** — OWA vs. CWA, `rdfs:subClassOf*`, `FILTER NOT EXISTS`, and `CONSTRUCT` rules.

## Track C — Vector Databases, Clinical ML & Neuro-Symbolic AI (~2.5 hours)
1. **[6.1 DuckDB 2.0 Vector Search, Hybrid RRF & IVF-Flat](../notebooks/06_vector_db_and_clinical_ml/01_duckdb_vector_search_and_hybrid_rag.ipynb)** — Rotmensch Health KG embeddings, Cosine/L2 geometry, RRF fusion, and ANN recall tradeoffs.
2. **[6.2 Missing Data (MCAR/MAR/MNAR), Rules & Clinical ML](../notebooks/06_vector_db_and_clinical_ml/02_missing_data_association_rules_and_clinical_ml.ipynb)** — IPW/MICE recovery, Apriori Conviction/Zhang, and leak-free Heart Failure calibration.
3. **[7.1 Neuro-Symbolic Text-to-SQL & Clinical Pub/Sub Agents](../notebooks/07_neuro_symbolic_agents/01_text_to_sql_and_clinical_pubsub_agents.ipynb)** — 4-agent DuckDB self-repair, Cabot clinical NER (NegEx + polysemy), and Prolog (`\+`) safety alerts.

---

## Cross-Reference: Legacy `lab2learn` & `llm2learn` → v2.0 Upgrade Map

| Legacy Path / Topic | v2.0 Replacement | Key Upgrades |
| :--- | :--- | :--- |
| `algebra/taxi`, `algebra/virus-medicamento` | Notebook **1.1** + Web `#algebra` | Executable RA engine, Division `÷` derivation, SQL compiler |
| `algebra/estradas`, `model/estradas` | Notebook **1.2** + Web `#algebra` | Order-swap isolation + 50k-row pushdown benchmark |
| `sql/taxi`, `sql/food-intake`, `sql/receitas` | Notebook **2.1** | DuckDB 2.0 replacing H2 1.4.197; 3-valued logic, `QUALIFY`, `EXPLAIN ANALYZE` |
| `sql/lab05-hierarquia`, `data/schedule` | Notebook **2.2** | Arbitrary-depth `WITH RECURSIVE`, cycle-safe paths, full CPM |
| `sql/nhanes`, `sql/faers` | Notebook **2.3** | Fixed CSV header bug; PRR/ROR/IC safety signals + confounding analysis |
| `xml/`, `api/`, `data/synthea/base/fhir` | Notebook **3.1** | Local `lxml 6.2` replacing dead Zorba + real HL7 FHIR R4 shredding |
| `network/cypher` | Notebook **4.1** + Web `#graphs` | Executable in-process Cypher engine (zero Neo4j Sandbox login needed) |
| `sql-network`, `network/symptoms-disease`, `network/pagerank` | Notebook **4.2** + Web `#graphs` | Reproducible NetworkX/SciPy replacing Gephi + Maslov–Sneppen null models |
| `sparql/exercises/lab06-sparql.ipynb` | Notebook **5.1** | Offline `RDFLib 7.6` SPARQL 1.1 + RDFS/OWL entailment + `CONSTRUCT` |
| `labs/2026/06-dbvec` & `llm2learn/agents/04-dbvec` | Notebook **6.1** + Web `#vectordb` | Full local 156-disease Rotmensch DuckDB vector DB + RRF + IVF-Flat |
| `machine-learning/` (Weka/Orange), `transformation/missing` | Notebook **6.2** | `scikit-learn 1.9`, fixed Zombie `kg/lb` bug, Heart Failure leakage demo |
| `llm2learn` (`agents/01..08`, `ner/`, `cabot`) | Notebook **7.1** + Web `#agents` | Clean-room Text-to-SQL self-repair, NegEx/polysemy NER, Prolog Pub/Sub |
