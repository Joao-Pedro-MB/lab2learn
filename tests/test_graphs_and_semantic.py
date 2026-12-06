"""Tests for Pillar 4 (Cypher & Network Science) and Pillar 5 (RDF/OWL & SPARQL 1.1)."""

from __future__ import annotations

import networkx as nx
import pytest

from lab2learn import graphs, semantic


def test_cypher_create_match_where_not_and_delete() -> None:
    pg = graphs.PropertyGraph()
    graphs.execute_cypher(pg, "CREATE (:Drug {name: 'Ibuprofen'})")
    graphs.execute_cypher(pg, "CREATE (:Drug {name: 'Acetaminophen'})")
    graphs.execute_cypher(pg, "CREATE (:Pathology {name: 'Fever'})")
    graphs.execute_cypher(pg, "CREATE (:SideEffect {name: 'GI Bleeding'})")
    graphs.execute_cypher(pg, "MATCH (d:Drug), (p:Pathology) CREATE (d)-[:TREATS]->(p)")
    graphs.execute_cypher(
        pg,
        "MATCH (d:Drug {name: 'Ibuprofen'}), (s:SideEffect {name: 'GI Bleeding'}) "
        "CREATE (d)-[:CAUSES]->(s)",
    )

    safe = graphs.execute_cypher(
        pg,
        """
        MATCH (d:Drug)-[:TREATS]->(:Pathology {name: 'Fever'})
        WHERE NOT (d)-[:CAUSES]->(:SideEffect {name: 'GI Bleeding'})
        RETURN d.name AS drug
        """,
    )
    assert [r["drug"] for r in safe] == ["Acetaminophen"]

    with pytest.raises(ValueError):
        graphs.execute_cypher(pg, "MATCH (d:Drug {name: 'Ibuprofen'}) DELETE d")
    graphs.execute_cypher(pg, "MATCH (d:Drug {name: 'Ibuprofen'}) DETACH DELETE d")
    rem = graphs.execute_cypher(pg, "MATCH (d:Drug) RETURN d.name AS drug")
    assert [r["drug"] for r in rem] == ["Acetaminophen"]


def test_cypher_aggregation_and_variable_length_paths() -> None:
    pg = graphs.PropertyGraph()
    graphs.execute_cypher(pg, "CREATE (:City {name: 'A'})-[:ROAD]->(:City {name: 'B'})")
    graphs.execute_cypher(pg, "MATCH (b:City {name: 'B'}) CREATE (b)-[:ROAD]->(:City {name: 'C'})")
    reach = graphs.execute_cypher(
        pg,
        "MATCH (:City {name: 'A'})-[:ROAD*1..2]->(dst:City) "
        "RETURN DISTINCT dst.name AS city ORDER BY city",
    )
    assert [r["city"] for r in reach] == ["B", "C"]
    cnt = graphs.execute_cypher(pg, "MATCH (c:City) RETURN COUNT(c) AS n")
    assert cnt[0]["n"] == 3


def test_pagerank_matches_networkx_with_dangling_nodes() -> None:
    g = nx.DiGraph([("B", "C"), ("C", "B"), ("D", "A"), ("D", "B"), ("E", "B"), ("E", "D")])
    pr_ours = graphs.pagerank_power_iteration(g, alpha=0.85, tol=1e-12, max_iter=500)
    pr_nx = nx.pagerank(g, alpha=0.85, tol=1e-12, max_iter=500)
    assert max(abs(pr_ours[n] - pr_nx[n]) for n in g) < 1e-9
    assert abs(sum(pr_ours.values()) - 1.0) < 1e-12


def test_bipartite_projections_and_null_modularity_zscore() -> None:
    edges = [
        ("p1", "Hgb"),
        ("p1", "HCT"),
        ("p2", "Hgb"),
        ("p2", "HCT"),
        ("p2", "Iron"),
        ("p3", "WBC"),
        ("p3", "PLT"),
    ]
    g_raw = graphs.project_bipartite_matrix(edges, mode="raw")
    g_newman = graphs.project_bipartite_matrix(edges, mode="newman")
    g_cos = graphs.project_bipartite_matrix(edges, mode="cosine")
    assert g_raw["Hgb"]["HCT"]["weight"] == 2.0
    assert g_newman["Hgb"]["HCT"]["weight"] == pytest.approx(1.5)
    assert g_cos["Hgb"]["HCT"]["weight"] == pytest.approx(1.0)

    karate = nx.karate_club_graph()
    stats = graphs.configuration_null_modularity_zscore(karate, n_null=10, seed=42)
    assert stats["q_observed"] > 0.35
    assert stats["z_score"] > 2.5


def test_rdf_owl_entailment_and_sparql_1_1() -> None:
    raw = semantic.build_biomedical_rdf_graph(max_dron_nodes=120)
    ent, inferred = semantic.materialize_rdfs_owl_closure(raw)
    assert inferred > 100

    # Property path on raw graph equals entailed direct rdf:type query
    q_path = """
    PREFIX lab: <https://lab2learn.org/onto#>
    SELECT DISTINCT ?d WHERE { ?d a/rdfs:subClassOf* lab:Analgesic }
    """
    q_direct = """
    PREFIX lab: <https://lab2learn.org/onto#>
    SELECT DISTINCT ?d WHERE { ?d a lab:Analgesic }
    """
    raw_via_path = {r["d"] for r in semantic.sparql_select(raw, q_path)}
    ent_direct = {r["d"] for r in semantic.sparql_select(ent, q_direct)}
    assert raw_via_path.issubset(ent_direct)
    assert {"Aspirin", "Ibuprofen", "Naproxen", "Celecoxib", "Acetaminophen"}.issubset(ent_direct)

    # Offline civic DBpedia subgraph query
    cities = semantic.sparql_select(
        raw,
        """
        PREFIX dbo: <https://dbpedia.org/ontology/>
        PREFIX dbr: <https://dbpedia.org/resource/>
        SELECT ?city WHERE { ?city a dbo:City ; dbo:leader/dbo:birthPlace dbr:Paris }
        """,
    )
    assert {r["city"] for r in cities} == {"Lille", "Lyon"}
