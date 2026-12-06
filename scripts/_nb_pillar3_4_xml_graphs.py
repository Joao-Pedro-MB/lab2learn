"""Pillar 3 & 4 Notebooks: XML/XSD/XPath + HL7 FHIR R4 Shredding, Property Graphs/Cypher & Network Science."""

from __future__ import annotations

from _nb_helpers import bootstrap_cell, build_notebook, code, exercise_cells, header_cell, md
from nbformat import NotebookNode


def nb_06_xml_xpath_and_fhir_shredding() -> tuple[str, NotebookNode]:
    rel_path = (
        "notebooks/03_semistructured_xml_fhir/01_xml_xpath_ontologies_and_fhir_shredding.ipynb"
    )
    cells: list[NotebookNode] = [
        header_cell(
            title="3.1 Semi-Structured Data: XML/XSD/XPath, DRON/PubChem Joins & HL7 FHIR R4 Shredding",
            pillar="Pillar 3 — Semi-Structured Data & Clinical Interoperability",
            rel_path=rel_path,
            legacy_origin="xml/ (dead Zorba & UNICAMP HTTP links) + api/ + data/synthea/base/fhir/",
            read_time="40 min",
            web_tab="graphs",
            summary=(
                "Replaces abandoned XQuery engines (`Zorba`, `TXQueryEngine`) and dead HTTP links with local "
                "**`lxml 6.2`** XSD schema validation & multi-axis XPath (`ancestor::`, `descendant::`), "
                "cross-XML **DRON $\\bowtie$ PubChem/ChEBI** ontology linking, and real **HL7 FHIR R4** "
                "longitudinal EHR JSON bundle shredding into DuckDB analytical star schemas!"
            ),
        ),
        bootstrap_cell(),
        md(
            """
## Layer 1 — Tree Data Models (XDM vs. JSON DOM) & Schema Drift Auditing

Hierarchical XML and JSON thrive when schemas are **recursive or deeply nested** (taxonomies like DRON `<drug><drug>...</drug></drug>` or HL7 FHIR `Bundle -> entry[] -> resource -> code.coding[]`).
Unlike relational tables, XML supports **document order**, **element attributes vs. text nodes**, and **XSD schema contracts** (`publications.xsd`).

> **Real-World Catch:** When we validate the original `publications.xml` against `publications.xsd` with `lxml.etree.XMLSchema`, real schema-drift errors surface immediately! Let's inspect them and run multi-axis XPath queries directly offline.
"""
        ),
        code(
            """
from lxml import etree
from lab2learn import datasets, grading, semistructured, sql_lab

pub_xml = datasets.data_path("semistructured", "publications.xml")
pub_xsd = datasets.data_path("semistructured", "publications.xsd")
auth_xml = datasets.data_path("semistructured", "authors.xml")

is_valid, xsd_errors = semistructured.validate_xml_xsd(pub_xml, pub_xsd)
print(f"publications.xml valid against publications.xsd? {is_valid} ({len(xsd_errors)} schema violations caught)")
for err in xsd_errors[:3]:
    print("  XSD diagnostic:", err)

# Multi-axis XPath queries over publications.xml & authors.xml
post_2010 = semistructured.eval_xpath(pub_xml, "count(//publication[year > 2010])")
en_categories = semistructured.eval_xpath(pub_xml, "//categories/category/label[@lang='en-US']/text()")
print(f"\\nPublications after 2010: {int(post_2010[0])}")
print(f"Sample English categories: {en_categories[:6]}")
"""
        ),
        md(
            """
## Layer 2 — Recursive DRON Ontology Traversal & Cross-XML PubChem/ChEBI Join

In `data/faers/dron.xml`, drugs are nested recursively by pharmacological class (`<drug>` inside `<drug>`).
Joining DRON with `data/semistructured/pubchem_chebi_synonyms.xml` links **chemical registry identifiers (`CHEBI:*`, PubChem `CID`)** to **clinical drug ontology parents** — bridging cheminformatics and clinical pharmacology!

## Layer 3 — Shredding Nested HL7 FHIR R4 Patient Bundles into DuckDB

Modern hospitals exchange Electronic Health Records via **HL7 FHIR R4 JSON Bundles**. Analysts cannot easily compute cohort readmission metrics on deeply nested JSON arrays — so production pipelines **shred** FHIR bundles into a normalized relational star schema (`fhir_patient`, `fhir_encounter`, `fhir_condition`, `fhir_medication`, `fhir_observation`).
"""
        ),
        code(
            """
# 1. Recursive DRON ontology depth distribution + PubChem/ChEBI join
dron_nodes = semistructured.parse_dron_hierarchy()
dron_pub_join = semistructured.join_dron_pubchem_chebi()
matched_join = [r for r in dron_pub_join if r["dron_match"] is not None]
print(f"DRON total nested <drug> nodes: {len(dron_nodes)} | Max depth: {max(n.depth for n in dron_nodes)}")
print(f"PubChem-ChEBI entries matched to DRON: {len(matched_join)} / {len(dron_pub_join)}")
for row in matched_join[:5]:
    print(f"  {row['chebi']:<12} | {row['dron_match']:<28} | parent={row['dron_parent']}")

# 2. Shred 4 real Synthea HL7 FHIR R4 patient bundles into DuckDB
fhir_con = semistructured.shred_fhir_bundles_to_duckdb()
summary_sql = '''
SELECT
    p.full_name,
    p.gender,
    p.city,
    COUNT(DISTINCT e.encounter_id) AS encounters,
    COUNT(DISTINCT c.condition_id) AS conditions,
    COUNT(DISTINCT m.med_req_id) AS medications
FROM fhir_patient p
LEFT JOIN fhir_encounter e ON p.patient_id = e.patient_id
LEFT JOIN fhir_condition c ON p.patient_id = c.patient_id
LEFT JOIN fhir_medication m ON p.patient_id = m.patient_id
GROUP BY p.full_name, p.gender, p.city
ORDER BY encounters DESC
'''
fhir_summary = sql_lab.query_pl(fhir_con, summary_sql)
print("\\nShredded Synthea HL7 FHIR R4 Cohort Summary:")
print(fhir_summary)

# Plot DRON ontology depth distribution
from collections import Counter
depth_counts = Counter(n.depth for n in dron_nodes)
depths = sorted(depth_counts.keys())
fig, ax = plt.subplots(figsize=(7.6, 3.5))
ax.bar([str(d) for d in depths], [depth_counts[d] for d in depths], color="#0D9488")
ax.set_xlabel("XML Nesting Depth inside DRON `<drug>` Hierarchy")
ax.set_ylabel("Number of Drug / Class Nodes")
ax.set_title("DRON Drug Ontology Tree Depth Profile")
plt.tight_layout()
plt.show()
"""
        ),
        md("---\n## Progressive Self-Graded Challenges"),
        *exercise_cells(
            tier="Tier 1 (Warm-Up)",
            title="XPath Predicate Collapse: Non-Brazilian Authors in `authors.xml`",
            prompt_md=(
                "Write a **single XPath expression** (no Python loops!) over `authors.xml` returning the names "
                "of all authors whose `country` attribute or child element is **not** `'Brazil'`."
            ),
            solution_code="""
# Query non-Brazilian authors directly via XML attributes (@country and @name)
non_br = semistructured.eval_xpath(auth_xml, "//author[not(@country='Brazil')]/@name")
print(f"Non-Brazilian authors ({len(non_br)}):", non_br)
grading.check_set(
    "3.1-T1",
    non_br,
    [
        "Genevieve Jomier",
        "Michel Zamfirouiu",
        "Peter Baumann",
        "Suman Nath",
        "Jie Liu",
        "Bodhi Priyantha",
        "Feng Zhao",
    ],
)
""",
            walkthrough_md=(
                "Notice the subtle XPath semantics of `!=` vs `not(... = ...)`: on a multi-valued node-set, "
                "`country != 'Brazil'` is true if *any* `<country>` child is not Brazil, whereas `not(country = 'Brazil')` "
                "is true only when *no* `<country>` child equals Brazil — critical for multi-affiliation authors!"
            ),
        ),
        *exercise_cells(
            tier="Tier 2 (Applied Engineering)",
            title="Ancestor-Axis Traversal in Recursive DRON XML (`ancestor::drug[2]`)",
            prompt_md=(
                "In `dron.xml`, find all DRON entries whose name contains `'warfarin'` (case-insensitive — honoring "
                "the original Questão 2 rule: *choose a drug different from Acetylsalicylic Acid!*) and extract their "
                "**grandparent pharmacological/chemical classes** (2 levels above in the `<drug>` tree) using "
                "`parse_dron_hierarchy()` or XPath `ancestor::drug[2]`."
            ),
            solution_code="""
warf_nodes = [n for n in dron_nodes if "warfarin" in n.name.lower()]
grandparents = {n.ancestors[-2] for n in warf_nodes if len(n.ancestors) >= 2}
print(f"Matched {len(warf_nodes)} warfarin DRON nodes; grandparent classes: {sorted(grandparents)}")
grading.check_condition("3.1-T2", len(warf_nodes) >= 1 and "CHROMENES" in grandparents, f"Found grandparent classes {sorted(grandparents)}")
""",
            walkthrough_md=(
                "XPath's reverse axis `ancestor::drug[2]` walks strictly up the DOM tree (index `[1]` is the immediate "
                "parent, `[2]` is the grandparent) — expressing in 16 characters what requires recursive CTEs in SQL."
            ),
        ),
        *exercise_cells(
            tier="Tier 3 (Boss Challenge)",
            title="30-Day Repeat Encounter Detection on Shredded HL7 FHIR R4 Bundles",
            prompt_md=(
                "Using the shredded DuckDB `fhir_encounter` and `fhir_patient` tables, write a SQL window query (`LAG`) "
                "that identifies every encounter occurring within **≤ 30 days** of the same patient's previous encounter "
                "end timestamp, returning `(full_name, enc_class, prev_end, start_ts, days_gap)`."
            ),
            solution_code="""
readmit_sql = '''
WITH ordered AS (
    SELECT
        p.full_name,
        e.enc_class,
        e.start_ts,
        e.end_ts,
        LAG(e.end_ts) OVER (PARTITION BY e.patient_id ORDER BY e.start_ts) AS prev_end
    FROM fhir_encounter e
    JOIN fhir_patient p ON p.patient_id = e.patient_id
    WHERE e.start_ts IS NOT NULL
)
SELECT
    full_name,
    enc_class,
    prev_end,
    start_ts,
    DATEDIFF('day', prev_end, start_ts) AS days_gap
FROM ordered
WHERE prev_end IS NOT NULL
  AND DATEDIFF('day', prev_end, start_ts) BETWEEN 0 AND 30
ORDER BY days_gap ASC
'''
readmit_df = sql_lab.query_pl(fhir_con, readmit_sql)
print(f"Encounters within 30 days of prior discharge: {len(readmit_df)}")
print(readmit_df.head(6))
grading.check_condition("3.1-T3", len(readmit_df) >= 1, f"Identified {len(readmit_df)} <=30-day repeat encounters across FHIR bundles")
""",
            walkthrough_md=(
                "Shredding HL7 FHIR R4 bundles into DuckDB lets you compose clinical interoperability standards with "
                "windowed temporal SQL (`LAG` + `DATEDIFF`) cleanly, avoiding brittle nested JSON loops."
            ),
        ),
    ]
    return rel_path, build_notebook(cells)


def nb_07_property_graphs_cypher_vs_sql() -> tuple[str, NotebookNode]:
    rel_path = "notebooks/04_graphs_and_networks/01_property_graphs_cypher_vs_sql.ipynb"
    cells: list[NotebookNode] = [
        header_cell(
            title="4.1 Property Graphs & Executable Cypher vs. SQL",
            pillar="Pillar 4 — Property Graphs & Network Science",
            rel_path=rel_path,
            legacy_origin="network/cypher/s01exercises/ (non-executable SQL kernel & dead Neo4j Sandbox v2)",
            read_time="35 min",
            web_tab="graphs",
            summary=(
                "No cloud Neo4j account required! Execute real **Cypher** (`CREATE`, `MATCH`, variable-length "
                "`*1..3` paths, `WHERE NOT (...)`, `DELETE`, `RETURN COUNT/COLLECT`) directly inside Python via "
                "`lab2learn.graphs.PropertyGraph`. Compare Cypher pattern matching head-to-head against SQL joins "
                "on **Pharmacovigilance Drug Repurposing** and **NHANES Co-Medication Triads**."
            ),
        ),
        bootstrap_cell(),
        md(
            """
## Layer 1 — Why Property Graphs Beat Multi-Hop Relational Joins

In a relational database, every additional hop across a many-to-many table requires another `JOIN` (and a separate index probe).
In a **Labeled Property Graph** $G = (V, E, L_V, T_E, P)$, relationships are **first-class typed edges** with adjacency pointers, so a 2-hop drug repurposing query reads like an ASCII diagram:
```cypher
MATCH (d1:Drug {name: 'Ibuprofen'})-[:TREATS]->(p:Pathology)<-[:TREATS]-(d2:Drug)
WHERE d1.name <> d2.name AND NOT (d2)-[:CAUSES]->(:SideEffect {name: 'GI Bleeding'})
RETURN DISTINCT d2.name AS safer_alternative, p.name AS indication
```
Notice how Cypher enforces **relationship isomorphism** (a single pattern match never traverses the same edge twice) and lets you negate whole subgraphs cleanly with `WHERE NOT (d2)-[:CAUSES]->(...)`!
"""
        ),
        code(
            """
from lab2learn import datasets, grading, graphs

pg = graphs.PropertyGraph()

# Populate a rich Pharmacovigilance Property Graph using executable Cypher!
setup_stmts = [
    "CREATE (:Drug {name: 'Aspirin', drugbank: 'DB00945', drug_class: 'NSAID'})",
    "CREATE (:Drug {name: 'Acetylsalicylic Acid', drugbank: 'DB00945', drug_class: 'NSAID'})",
    "CREATE (:Drug {name: 'Ibuprofen', drugbank: 'DB01050', drug_class: 'NSAID'})",
    "CREATE (:Drug {name: 'Naproxen', drugbank: 'DB00788', drug_class: 'NSAID'})",
    "CREATE (:Drug {name: 'Acetaminophen', drugbank: 'DB00316', drug_class: 'Analgesic'})",
    "CREATE (:Drug {name: 'Dipyrone', drugbank: 'DB04817', drug_class: 'Analgesic'})",
    "CREATE (:Drug {name: 'Metamizole', drugbank: 'DB04817', drug_class: 'Analgesic'})",
    "CREATE (:Pathology {name: 'Fever'})",
    "CREATE (:Pathology {name: 'Inflammation'})",
    "CREATE (:Pathology {name: 'Acute Pain'})",
    "CREATE (:SideEffect {name: 'GI Bleeding', severity: 'high'})",
    "CREATE (:SideEffect {name: 'Hepatotoxicity', severity: 'high'})",
    "CREATE (:SideEffect {name: 'Agranulocytosis', severity: 'high'})",
    # Link :SAME_AS synonyms automatically via shared drugbank ID!
    "MATCH (a:Drug), (b:Drug) WHERE a.drugbank = b.drugbank AND a.name < b.name CREATE (a)-[:SAME_AS]->(b)",
    # Link treatments
    "MATCH (d:Drug {name: 'Aspirin'}), (p:Pathology {name: 'Fever'}) CREATE (d)-[:TREATS]->(p)",
    "MATCH (d:Drug {name: 'Aspirin'}), (p:Pathology {name: 'Inflammation'}) CREATE (d)-[:TREATS]->(p)",
    "MATCH (d:Drug {name: 'Ibuprofen'}), (p:Pathology {name: 'Fever'}) CREATE (d)-[:TREATS]->(p)",
    "MATCH (d:Drug {name: 'Ibuprofen'}), (p:Pathology {name: 'Inflammation'}) CREATE (d)-[:TREATS]->(p)",
    "MATCH (d:Drug {name: 'Ibuprofen'}), (p:Pathology {name: 'Acute Pain'}) CREATE (d)-[:TREATS]->(p)",
    "MATCH (d:Drug {name: 'Naproxen'}), (p:Pathology {name: 'Inflammation'}) CREATE (d)-[:TREATS]->(p)",
    "MATCH (d:Drug {name: 'Acetaminophen'}), (p:Pathology {name: 'Fever'}) CREATE (d)-[:TREATS]->(p)",
    "MATCH (d:Drug {name: 'Acetaminophen'}), (p:Pathology {name: 'Acute Pain'}) CREATE (d)-[:TREATS]->(p)",
    "MATCH (d:Drug {name: 'Dipyrone'}), (p:Pathology {name: 'Fever'}) CREATE (d)-[:TREATS]->(p)",
    "MATCH (d:Drug {name: 'Dipyrone'}), (p:Pathology {name: 'Acute Pain'}) CREATE (d)-[:TREATS]->(p)",
    # Link adverse reactions
    "MATCH (d:Drug {name: 'Aspirin'}), (s:SideEffect {name: 'GI Bleeding'}) CREATE (d)-[:CAUSES]->(s)",
    "MATCH (d:Drug {name: 'Ibuprofen'}), (s:SideEffect {name: 'GI Bleeding'}) CREATE (d)-[:CAUSES]->(s)",
    "MATCH (d:Drug {name: 'Naproxen'}), (s:SideEffect {name: 'GI Bleeding'}) CREATE (d)-[:CAUSES]->(s)",
    "MATCH (d:Drug {name: 'Acetaminophen'}), (s:SideEffect {name: 'Hepatotoxicity'}) CREATE (d)-[:CAUSES]->(s)",
    "MATCH (d:Drug {name: 'Dipyrone'}), (s:SideEffect {name: 'Agranulocytosis'}) CREATE (d)-[:CAUSES]->(s)",
]
for stmt in setup_stmts:
    graphs.execute_cypher(pg, stmt)

print(f"Graph built: {len(pg.nodes)} nodes, {len(pg.edges)} relationships.")
syns = graphs.execute_cypher(pg, "MATCH (a:Drug)-[:SAME_AS]->(b:Drug) RETURN a.name AS canonical, b.name AS alias ORDER BY canonical")
print("Automatic :SAME_AS synonym links:", syns)
"""
        ),
        md("---\n## Progressive Self-Graded Challenges"),
        *exercise_cells(
            tier="Tier 1 (Warm-Up)",
            title="Count Treatments per Drug via Cypher Aggregation",
            prompt_md=(
                "Write a Cypher query returning `(drug, n_conditions)` for every `:Drug` that `:TREATS` at least one "
                "`:Pathology`, ordered by `n_conditions DESC`."
            ),
            solution_code="""
ex1_rows = graphs.execute_cypher(
    pg,
    '''
    MATCH (d:Drug)-[:TREATS]->(p:Pathology)
    RETURN d.name AS drug, COUNT(DISTINCT p.name) AS n_conditions
    ORDER BY n_conditions DESC
    ''',
)
print(ex1_rows)
top_drug = ex1_rows[0]
grading.check_condition("4.1-T1", top_drug["drug"] == "Ibuprofen" and top_drug["n_conditions"] == 3, f"Top drug is {top_drug}")
""",
            walkthrough_md=(
                "Just like SQL `GROUP BY`, Cypher implicitly groups by every non-aggregated projection expression (`d.name`) "
                "whenever an aggregation like `COUNT(DISTINCT p.name)` appears in `RETURN`."
            ),
        ),
        *exercise_cells(
            tier="Tier 2 (Applied Engineering)",
            title="Toxicity-Avoiding Drug Substitution (2-Hop Repurposing + Negated Pattern)",
            prompt_md=(
                "A patient taking **Ibuprofen** for **Fever** develops **GI Bleeding**. Write a single Cypher query "
                "finding all alternative `:Drug` candidates that:\n"
                "1. `:TREATS` **Fever**,\n"
                "2. Are **not** Ibuprofen, AND\n"
                "3. Do **NOT** have a `:CAUSES` edge to `'GI Bleeding'`!"
            ),
            solution_code="""
ex2_rows = graphs.execute_cypher(
    pg,
    '''
    MATCH (d1:Drug {name: 'Ibuprofen'})-[:TREATS]->(p:Pathology {name: 'Fever'})<-[:TREATS]-(d2:Drug)
    WHERE d2.name <> 'Ibuprofen' AND NOT (d2)-[:CAUSES]->(:SideEffect {name: 'GI Bleeding'})
    RETURN DISTINCT d2.name AS safer_alternative
    ORDER BY safer_alternative
    ''',
)
alts = [r["safer_alternative"] for r in ex2_rows]
print("GI-safe Fever alternatives to Ibuprofen:", alts)
grading.check_set("4.1-T2", alts, ["Acetaminophen", "Dipyrone"])
""",
            walkthrough_md=(
                "Notice how Aspirin is automatically excluded by `NOT (d2)-[:CAUSES]->(:SideEffect {name: 'GI Bleeding'})`, "
                "leaving `Acetaminophen` and `Dipyrone` cleanly without needing an explicit SQL `LEFT JOIN ... WHERE IS NULL`."
            ),
        ),
        *exercise_cells(
            tier="Tier 3 (Boss Challenge)",
            title="Alias-Aware Multi-Hop Discovery via Variable-Length `:SAME_AS` + `:TREATS`",
            prompt_md=(
                "Suppose a physician searches for `'Metamizole'` (which has **no direct `:TREATS` edges** — only a "
                "`:SAME_AS` link to `'Dipyrone'`). Write a Cypher query traversing undirected `:SAME_AS` followed by "
                "`:TREATS` (`(alias:Drug {name: 'Metamizole'})-[:SAME_AS]-(canon:Drug)-[:TREATS]->(p:Pathology)`) "
                "to infer every pathology treatable by Metamizole!"
            ),
            solution_code="""
ex3_rows = graphs.execute_cypher(
    pg,
    '''
    MATCH (alias:Drug {name: 'Metamizole'})-[:SAME_AS]-(canon:Drug)-[:TREATS]->(p:Pathology)
    RETURN canon.name AS canonical_drug, p.name AS inferred_indication
    ORDER BY inferred_indication
    ''',
)
print("Inferred indications for Metamizole via :SAME_AS equivalence:", ex3_rows)
grading.check_set("4.1-T3", [r["inferred_indication"] for r in ex3_rows], ["Acute Pain", "Fever"])
""",
            walkthrough_md=(
                "Because the `:SAME_AS` edge was created as `(Dipyrone)-[:SAME_AS]->(Metamizole)` (alphabetical order), "
                "a directed `-[:SAME_AS]->` from Metamizole would return 0 rows! Using undirected `-[:SAME_AS]-` handles "
                "symmetric synonym equivalence regardless of edge orientation."
            ),
        ),
    ]
    return rel_path, build_notebook(cells)


def nb_08_sql_to_network_and_biomedical_graphs() -> tuple[str, NotebookNode]:
    rel_path = "notebooks/04_graphs_and_networks/02_sql_to_network_and_biomedical_graphs.ipynb"
    cells: list[NotebookNode] = [
        header_cell(
            title="4.2 SQL-to-Network Projections, PageRank, Modularity & Null-Model Testing",
            pillar="Pillar 4 — Property Graphs & Network Science",
            rel_path=rel_path,
            legacy_origin="sql-network/nhanes-fishbone + network/symptoms-disease + network/pagerank (Gephi/Cytoscape)",
            read_time="45 min",
            web_tab="graphs",
            summary=(
                "Replaces manual Gephi/Cytoscape GUI clicks with reproducible **NetworkX 3.7 + SciPy 1.18** graph "
                "analytics: (1) project **CDC NHANES 2005–2006 Hematology Fishbone** reference-range anomalies "
                "(`WBC, Hgb, HCT, PLT`) via raw $B^T B$ vs. **Newman hyperbolic** vs. **Cosine** weighting; "
                "(2) verify glass-box **PageRank** against NetworkX to `< 1e-10`; and (3) analyze the **Zhou et al. (2014) "
                "Human Symptoms–Disease Network** (*Nature Communications*) for bridge diseases, **Louvain Modularity $Q$**, "
                "and **Maslov–Sneppen configuration null-model $z$-scores**!"
            ),
        ),
        bootstrap_cell(),
        md(
            r"""
## Layer 1 — SQL-to-Network: Projecting NHANES Hematology Anomalies (`WBC, Hgb, HCT, PLT`)

Clinical labs draw the four Complete Blood Count (CBC) pillars as a **Hematology Fishbone** (`LBXWBCSI` White Blood Cells, `LBXHGB` Hemoglobin, `LBXHCT` Hematocrit, `LBXPLTSI` Platelets).
In DuckDB SQL, we join every NHANES 2005–2006 individual against their **age- and sex-specific normal ranges** (`nhanes_ref_ranges`), producing a bipartite graph `Patient --[out_of_range]--> Biomarker`.

### Why Naive Bipartite Projection ($A = B^T B$) Creates Hairballs
A patient with 12 abnormal markers contributes $\binom{12}{2} = 66$ unweighted edges, swamping specific 2-marker pairs!
**Newman's hyperbolic weighting** (Newman, 2001) discounts each entity $u$ of degree $k_u$ by $\frac{1}{k_u - 1}$, while **Cosine normalization** $\frac{|N(i)\cap N(j)|}{\sqrt{|N(i)||N(j)|}}$ removes biomarker prevalence bias.
"""
        ),
        code(
            """
import csv
import networkx as nx
from lab2learn import datasets, grading, graphs, sql_lab

con = datasets.connect_nhanes_faers_duckdb()

# 1. SQL-to-Network: extract (SEQN, variable) anomaly bipartite edges in DuckDB!
bipartite_sql = '''
WITH melted AS (
    SELECT SEQN, RIAGENDR AS gender, RIDAGEYR AS age, 'LBXWBCSI' AS var, LBXWBCSI AS val FROM nhanes_hematology
    UNION ALL SELECT SEQN, RIAGENDR, RIDAGEYR, 'LBXHGB', LBXHGB FROM nhanes_hematology
    UNION ALL SELECT SEQN, RIAGENDR, RIDAGEYR, 'LBXHCT', LBXHCT FROM nhanes_hematology
    UNION ALL SELECT SEQN, RIAGENDR, RIDAGEYR, 'LBXPLTSI', LBXPLTSI FROM nhanes_hematology
    UNION ALL SELECT SEQN, RIAGENDR, RIDAGEYR, 'LBXIRN', LBXIRN FROM nhanes_hematology
    UNION ALL SELECT SEQN, RIAGENDR, RIDAGEYR, 'LBXMCVSI', LBXMCVSI FROM nhanes_hematology
    UNION ALL SELECT SEQN, RIAGENDR, RIDAGEYR, 'LBXRDW', LBXRDW FROM nhanes_hematology
)
SELECT DISTINCT CAST(m.SEQN AS VARCHAR) AS seqn, m.var
FROM melted m
JOIN nhanes_ref_ranges r
  ON r.variable = m.var
 AND CAST(r.gender AS INTEGER) = CAST(m.gender AS INTEGER)
 AND m.age BETWEEN r.ageStart AND r.ageEnd
WHERE m.val IS NOT NULL AND (m.val < r.min OR m.val > r.max)
'''
bip_edges = [(r[0], r[1]) for r in con.execute(bipartite_sql).fetchall()]
print(f"NHANES Hematology anomaly bipartite edges extracted: {len(bip_edges)}")

g_raw = graphs.project_bipartite_matrix(bip_edges, mode="raw")
g_cos = graphs.project_bipartite_matrix(bip_edges, mode="cosine")
print("\\nTop co-deviating hematology biomarker pairs (Raw count vs. Cosine normalized):")
for u, v, d in sorted(g_cos.edges(data=True), key=lambda x: -x[2]["weight"])[:6]:
    print(f"  {u:<10} <-> {v:<10} | raw={g_raw[u][v]['weight']:6.0f} | cosine={d['weight']:.3f}")
"""
        ),
        md(
            """
## Layer 2 — Human Symptoms–Disease Network (Zhou et al., 2014 *Nature Communications*)

Load the real **Human Symptoms–Disease Network** (`data/networks/symptoms_disease_nodes.csv` & `edges.csv`), where nodes are MeSH diseases and edge weights capture cosine similarity of shared clinical symptom profiles.
We compare:
- **Hubs (high weighted degree)** vs. **Bridges (high Brandes betweenness, moderate degree)** that connect distinct medical specialties (e.g., systemic inflammatory or neurologic syndromes),
- **Louvain Modularity ($Q$)** vs. **Maslov–Sneppen degree-preserving null models** ($z$-score proving communities are genuine biology, not degree-sequence artifacts!).
"""
        ),
        code(
            """
sd_graph = nx.Graph()
with datasets.data_path("networks", "symptoms_disease_nodes.csv").open(encoding="utf-8") as f:
    for row in csv.DictReader(f):
        sd_graph.add_node(row["NAME"], mesh=row["MESH"])
with datasets.data_path("networks", "symptoms_disease_edges.csv").open(encoding="utf-8") as f:
    for row in csv.DictReader(f):
        w = float(row["WEIGHT"])
        if w >= 0.35:
            sd_graph.add_edge(row["SOURCE"], row["TARGET"], weight=w)

# Analyze giant connected component
lcc_nodes = max(nx.connected_components(sd_graph), key=len)
sd_lcc = sd_graph.subgraph(lcc_nodes).copy()
comms, q_obs = graphs.detect_communities_louvain(sd_lcc, seed=42)
pr_ours = graphs.pagerank_power_iteration(sd_lcc, alpha=0.85)
pr_nx = nx.pagerank(sd_lcc, alpha=0.85, weight="weight")
max_pr_err = max(abs(pr_ours[n] - pr_nx[n]) for n in sd_lcc.nodes())
print(f"Symptoms-Disease LCC: {sd_lcc.number_of_nodes()} diseases, {sd_lcc.number_of_edges()} edges")
print(f"Louvain communities: {len(comms)} | Modularity Q = {q_obs:.4f} | Glass-box PageRank max error vs NX = {max_pr_err:.2e}")

btw = nx.betweenness_centrality(sd_lcc, k=min(120, sd_lcc.number_of_nodes()), seed=42)
top_bridges = sorted(btw.items(), key=lambda x: -x[1])[:8]
print("\\nTop Bridge Diseases (highest betweenness connecting MeSH modules):")
for name, score in top_bridges[:6]:
    print(f"  {name:<36} | MeSH={sd_lcc.nodes[name].get('mesh','?'):<4} | deg={sd_lcc.degree(name):>3} | betweenness={score:.4f}")

# Visualize Karate Club community & Symptoms-Disease degree vs betweenness scatter
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
karate = nx.karate_club_graph()
k_comms, k_q = graphs.detect_communities_louvain(karate, seed=42)
k_pr = graphs.pagerank_power_iteration(karate)
pos = nx.spring_layout(karate, seed=42)
palette = ["#2563EB", "#E11D48", "#0D9488", "#D97706"]
node_colors = [palette[next(i for i, c in enumerate(k_comms) if n in c) % len(palette)] for n in karate.nodes()]
nx.draw_networkx(
    karate, pos=pos, ax=axes[0], node_color=node_colors,
    node_size=[3800 * k_pr[n] for n in karate.nodes()],
    edge_color="#CBD5E1", font_size=7, font_color="white",
)
axes[0].set_title(f"Zachary's Karate Club (Louvain Q={k_q:.3f}, size=PageRank)")
axes[0].axis("off")

degs = [sd_lcc.degree(n) for n in sd_lcc.nodes()]
btws = [btw[n] for n in sd_lcc.nodes()]
axes[1].scatter(degs, btws, alpha=0.55, s=22, color="#7C3AED")
for name, score in top_bridges[:4]:
    axes[1].annotate(name[:20], (sd_lcc.degree(name), score), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
axes[1].set_xlabel("Node Degree")
axes[1].set_ylabel("Betweenness Centrality")
axes[1].set_title("Human Symptoms–Disease Network: Hubs vs. Bridges")
plt.tight_layout()
plt.show()
"""
        ),
        md("---\n## Progressive Self-Graded Challenges"),
        *exercise_cells(
            tier="Tier 1 (Warm-Up)",
            title="Verify Glass-Box PageRank Parity with NetworkX on Wikipedia Graph",
            prompt_md=(
                "Load `data/networks/pagerank_wikipedia.csv` as a directed graph (`nx.DiGraph`), compute "
                "`graphs.pagerank_power_iteration(g, alpha=0.85)`, and verify it matches `nx.pagerank(g, alpha=0.85)` "
                "to within `1e-9` — including exact dangling-node mass redistribution!"
            ),
            solution_code="""
wiki_g = nx.DiGraph()
with datasets.data_path("networks", "pagerank_wikipedia.csv").open(encoding="utf-8") as f:
    for row in csv.DictReader(f):
        wiki_g.add_edge(row["source"].strip(), row["target"].strip())
pr_a = graphs.pagerank_power_iteration(wiki_g, alpha=0.85, tol=1e-12, max_iter=500)
pr_b = nx.pagerank(wiki_g, alpha=0.85, tol=1e-12, max_iter=500)
err = max(abs(pr_a[n] - pr_b[n]) for n in wiki_g.nodes())
top_node = max(pr_a, key=lambda n: pr_a[n])
print(f"Wikipedia PageRank top node='{top_node}' ({pr_a[top_node]:.4f}) | max |diff|={err:.2e}")
grading.check_condition("4.2-T1a", err < 1e-9, f"Glass-box PageRank matches NetworkX (max diff={err:.2e})")
grading.check_condition("4.2-T1b", top_node == "B", "Node B is the highest-PageRank authority in the Wikipedia graph")
""",
            walkthrough_md=(
                "Node `A` in the Wikipedia PageRank graph is a **dangling sink** (out-degree 0). If you forget to "
                "redistribute its mass `alpha * sum(r[dangling]) / N` each iteration, total probability leaks below 1 "
                "and scores diverge from the stationary Markov distribution!"
            ),
        ),
        *exercise_cells(
            tier="Tier 2 (Applied Engineering)",
            title="Hematology Co-Deviation: Why Hgb & HCT Dominate Cosine Projection",
            prompt_md=(
                "Inspect the Cosine-normalized NHANES Hematology projection `g_cos` built above. Find the single "
                "strongest biomarker pair `(u, v)` and confirm clinically why those two lab tests co-deviate so tightly."
            ),
            solution_code="""
best_pair = max(g_cos.edges(data=True), key=lambda e: e[2]["weight"])
pair_set = {best_pair[0], best_pair[1]}
print(f"Strongest co-deviating NHANES pair: {best_pair[0]} <-> {best_pair[1]} (cosine={best_pair[2]['weight']:.4f})")
grading.check_set("4.2-T2", pair_set, {"LBXHGB", "LBXHCT"})
""",
            walkthrough_md=(
                "`LBXHGB` (Hemoglobin) and `LBXHCT` (Hematocrit) are physiologically coupled (~3:1 ratio in red blood "
                "cell volume/anemia panels), giving them the highest cosine co-deviation across the NHANES cohort!"
            ),
        ),
        *exercise_cells(
            tier="Tier 3 (Boss Challenge)",
            title="Statistical Significance of Communities via Maslov–Sneppen Configuration Null Model",
            prompt_md=(
                "A high modularity $Q$ alone can fool analysts on sparse graphs! Run "
                "`graphs.configuration_null_modularity_zscore(karate, n_null=15, seed=42)` on Zachary's Karate Club "
                "and verify that its observed $Q$ beats the degree-preserving random null ensemble with **$z > 3.0$**."
            ),
            solution_code="""
null_stats = graphs.configuration_null_modularity_zscore(karate, n_null=15, seed=42)
print("Maslov–Sneppen Configuration Null Test on Zachary's Karate Club:")
for k, v in null_stats.items():
    print(f"  {k:<14}: {v:.4f}")
grading.check_condition(
    "4.2-T3",
    null_stats["z_score"] > 3.0,
    f"Karate Club community split is statistically significant (z={null_stats['z_score']:.2f} > 3.0)",
)
""",
            walkthrough_md=(
                "Even completely random sparse graphs with the same degree sequence achieve $Q \\approx 0.25\\text{--}0.32$ "
                "under greedy Louvain optimization! Computing a degree-preserving configuration $z$-score separates "
                "genuine social/biological modularity from finite-size noise."
            ),
        ),
    ]
    return rel_path, build_notebook(cells)
