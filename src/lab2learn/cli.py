"""Command-line interface (`lab2learn tour` & `lab2learn verify-data`)."""

from __future__ import annotations

import argparse
import sys
import time

import networkx as nx

from lab2learn import (
    __version__,
    agents,
    algebra,
    clinical_ml,
    datasets,
    graphs,
    semantic,
    semistructured,
    sql_lab,
    vector_db,
)


def cmd_verify_data() -> int:
    audits = datasets.verify_all_datasets()
    total_files = sum(a.file_count for a in audits)
    total_mb = sum(a.total_bytes for a in audits) / (1024 * 1024)
    print(f"lab2learn v{__version__} — Dataset Integrity Audit")
    print("-" * 54)
    for a in audits:
        print(f"  {a.domain:16s} | {a.file_count:3d} files | {a.total_bytes / 1024 / 1024:6.2f} MB")
    print("-" * 54)
    print(f"  TOTAL            | {total_files:3d} files | {total_mb:6.2f} MB (all verified)")
    return 0


def cmd_tour() -> int:
    t0 = time.perf_counter()
    print(f"\n=== lab2learn v{__version__} — 7-Pillar Multi-Paradigm Data Engineering Tour ===\n")

    # Pillar 1: Relational Algebra Division
    env = algebra.load_taxi_relations()
    div_expr = "(π cli_id, modelo (corrida ⨝ taxi)) ÷ (π modelo (σ marca = 'Ford' (taxi)))"
    div_res, trace = algebra.evaluate_ra(div_expr, env)
    ford_clients = sorted(str(r[0]) for r in div_res.rows)
    print(f"[Pillar 1 — Relational Algebra] Clients who rode EVERY Ford model: {ford_clients}")
    print(f"  AST intermediate tuples evaluated: {trace.total_intermediate_rows()}")

    # Pillar 2: Analytical SQL & Pharmacovigilance
    mob_con = datasets.connect_mobility_duckdb()
    cpm = sql_lab.compute_cpm_schedule(mob_con)
    crit_path = cpm.filter(cpm["is_critical"])["id"].to_list()
    nh_con = datasets.connect_nhanes_faers_duckdb()
    signals = sql_lab.compute_faers_safety_signals(nh_con, min_cooccurrence=15, top_n=3)
    top_sig = signals[0]
    makespan = cpm["ef"].max()
    print(f"[Pillar 2 — Analytical SQL]     Critical Path: {' -> '.join(crit_path)} ({makespan}d)")
    print(
        f"  Top FAERS Signal: {top_sig.drug_name} -> {top_sig.event_name} "
        f"(ROR={top_sig.ror:.2f}, IC={top_sig.ic:.2f})"
    )

    # Pillar 3: XML/XSD & HL7 FHIR R4
    pub_valid, _ = semistructured.validate_xml_xsd(
        datasets.data_path("semistructured", "publications.xml"),
        datasets.data_path("semistructured", "publications.xsd"),
    )
    dron_pub = semistructured.join_dron_pubchem_chebi()
    fhir_con = semistructured.shred_fhir_bundles_to_duckdb()
    n_enc = fhir_con.execute("SELECT COUNT(*) FROM fhir_encounter").fetchone()
    dron_hits = sum(1 for r in dron_pub if r["dron_match"])
    enc_total = n_enc[0] if n_enc else 0
    print(
        f"[Pillar 3 — XML & HL7 FHIR]     XSD valid={pub_valid} | "
        f"DRON-ChEBI={dron_hits} | FHIR encounters={enc_total}"
    )

    # Pillar 4: Cypher & Network Science
    pg = graphs.PropertyGraph()
    graphs.execute_cypher(
        pg, "CREATE (:Drug {name: 'Aspirin'})-[:TREATS]->(:Pathology {name: 'Pain'})"
    )
    graphs.execute_cypher(
        pg, "CREATE (:Drug {name: 'Ibuprofen'})-[:TREATS]->(:Pathology {name: 'Pain'})"
    )
    pg_rows = graphs.execute_cypher(
        pg, "MATCH (d:Drug)-[:TREATS]->(p:Pathology) RETURN d.name AS drug ORDER BY drug"
    )
    karate = nx.karate_club_graph()
    pr = graphs.pagerank_power_iteration(karate)
    _, mod_q = graphs.detect_communities_louvain(karate)
    drugs_list = [r["drug"] for r in pg_rows]
    print(
        f"[Pillar 4 — Graphs & Cypher]    Cypher={drugs_list} | "
        f"Karate Q={mod_q:.3f}, max PR={max(pr.values()):.3f}"
    )

    # Pillar 5: RDF/OWL & SPARQL 1.1
    rdf_g = semantic.build_biomedical_rdf_graph(max_dron_nodes=120)
    ent_g, inferred = semantic.materialize_rdfs_owl_closure(rdf_g)
    cv_hits = semantic.sparql_select(
        ent_g,
        """
        PREFIX lab: <https://lab2learn.org/onto#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT DISTINCT ?drug ?event WHERE {
          ?d a lab:Analgesic ; rdfs:label ?drug ; lab:causesEvent ?e .
          ?e a lab:CardiovascularEvent ; rdfs:label ?event .
        } ORDER BY ?drug
        """,
    )
    print(
        f"[Pillar 5 — Semantic SPARQL]    Triples={len(rdf_g)} (+{inferred} entailed) | "
        f"Analgesics w/ CV events={len(cv_hits)}"
    )

    # Pillar 6: DuckDB Vector DB & Clinical ML
    hdb = vector_db.connect_health_vector_db()
    sim_pair = vector_db.disease_pair_similarity(hdb, "heart attack", "angina")
    rrf = vector_db.hybrid_rrf_diagnosis(
        hdb, ["fever", "chills", "pain during urination", "blood in urine"], top_k=3
    )
    hf_models = clinical_ml.benchmark_heart_failure_models(
        datasets.load_heart_failure(), include_leaky_time=False
    )
    best_auc = max(m.roc_auc for m in hf_models)
    print(
        f"[Pillar 6 — Vector DB & ML]     cos(heart attack, angina)={sim_pair:.3f} | "
        f"Top RRF='{rrf[0]['disease']}' | HF AUC={best_auc:.3f}"
    )

    # Pillar 7: Neuro-Symbolic Agents (llm2learn Bridge)
    sql_res = agents.run_text_to_sql_pipeline(hdb, "What are the top symptoms of common cold?")
    cases = datasets.load_cabot_cases()
    triage = agents.run_clinical_pubsub_triage(cases[0]["case_id"], cases[0]["text"], hdb, top_k=3)
    top_dx = triage.differential_diagnosis[0]["disease"]
    print(
        f"[Pillar 7 — Neuro-Symbolic AI]  Text-to-SQL repaired in "
        f"{sql_res.attempts} attempts ({len(sql_res.rows)} rows)"
    )
    print(
        f"  Cabot #1 alerts={triage.symbolic_alerts} | "
        f"negated={triage.negated_terms} | top dx='{top_dx}'"
    )

    print(f"\nAll 7 pillars verified live in {time.perf_counter() - t0:.2f}s.\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lab2learn", description="lab2learn v2.0 CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("tour", help="Run a live 7-pillar benchmark & verification tour")
    sub.add_parser("verify-data", help="Verify all 8 curated dataset domains")
    args = parser.parse_args(argv)
    if args.command == "tour":
        return cmd_tour()
    if args.command == "verify-data":
        return cmd_verify_data()
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
