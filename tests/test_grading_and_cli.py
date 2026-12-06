"""Tests for grading, CLI, RA theta/semijoins, SPARQL CONSTRUCT, and multi-hop Datalog."""

from __future__ import annotations

import pytest

from lab2learn import agents, algebra, cli, grading, semantic


def test_grading_check_relation_pass_and_fail() -> None:
    rel = algebra.Relation.from_rows("r", ("id", "name"), [(1, "A"), (2, "B")])
    res = grading.check_relation("g1", rel, ("id", "name"), [(2, "B"), (1, "A")])
    assert res.passed
    with pytest.raises(AssertionError):
        grading.check_relation("g2", rel, ("id", "other"), [(1, "A"), (2, "B")])
    with pytest.raises(AssertionError):
        grading.check_relation("g3", rel, ("id", "name"), [(1, "A")])


def test_grading_check_set_pass_and_fail() -> None:
    assert grading.check_set("s1", [1, 2, 2], {1, 2}).passed
    with pytest.raises(AssertionError):
        grading.check_set("s2", [1], [1, 2])


def test_grading_check_scalar_pass_and_fail() -> None:
    assert grading.check_scalar("sc1", 0.50001, 0.5, atol=1e-4).passed
    with pytest.raises(AssertionError):
        grading.check_scalar("sc2", 0.8, 0.5, atol=1e-3)


def test_grading_check_condition_pass_and_fail() -> None:
    assert grading.check_condition("c1", lambda: True, "ok").passed
    with pytest.raises(AssertionError):
        grading.check_condition("c2", False, "must fail")


def test_cli_verify_data_and_tour_exit_zero() -> None:
    assert cli.main(["verify-data"]) == 0
    assert cli.main(["tour"]) == 0


def test_algebra_theta_join_and_semijoin() -> None:
    env = algebra.load_taxi_relations()
    semi, _ = algebra.evaluate_ra("π placa (taxi ⋉ corrida)", env)
    assert len(semi) == 8
    assert ("KJH2345",) not in semi.rows

    r1 = algebra.Relation.from_rows("r1", ("a", "x"), [(1, 10), (2, 25)])
    r2 = algebra.Relation.from_rows("r2", ("b", "y"), [(1, 15), (2, 20)])
    theta, _ = algebra.evaluate_ra("r1 ⨝[x < y] r2", {"r1": r1, "r2": r2})
    assert len(theta) == 2


def test_sparql_construct_bleeding_interactions() -> None:
    raw = semantic.build_biomedical_rdf_graph(max_dron_nodes=80)
    ent, _ = semantic.materialize_rdfs_owl_closure(raw)
    res_g = ent.query(
        """
        PREFIX lab: <https://lab2learn.org/onto#>
        PREFIX mesh: <https://id.nlm.nih.gov/mesh/>
        CONSTRUCT { ?d1 lab:bleedingRisk ?d2 }
        WHERE {
            ?d1 lab:interactsWith ?d2 ; lab:causesEvent mesh:Gastrointestinal_Hemorrhage .
            ?d2 lab:causesEvent mesh:Gastrointestinal_Hemorrhage .
            FILTER (STR(?d1) < STR(?d2))
        }
        """
    ).graph
    assert res_g is not None
    assert len(res_g) >= 2


def test_logic_engine_multihop_transitive_closure() -> None:
    eng = agents.LogicEngine()
    eng.load_program(
        """
        edge(cps, jnd).
        edge(jnd, spo).
        edge(spo, snc).
        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- edge(X, Y), reach(Y, Z).
        """
    )
    sols = {s["Dst"] for s in eng.query("reach(cps, Dst).")}
    assert sols == {"jnd", "spo", "snc"}


def test_logic_engine_stratified_double_negation() -> None:
    eng = agents.LogicEngine()
    eng.load_program(
        """
        drug(aspirin).
        drug(ibuprofen).
        drug(acetaminophen).
        gi_risk(aspirin).
        gi_risk(ibuprofen).
        safe_for_ulcer(D) :- drug(D), \\+ gi_risk(D).
        """
    )
    assert [s["D"] for s in eng.query("safe_for_ulcer(D).")] == ["acetaminophen"]


def test_relation_format_table_and_to_dicts() -> None:
    rel = algebra.Relation.from_rows("demo", ("k", "v"), [("a", 1), ("b", None)])
    tbl = rel.format_table()
    assert "NULL" in tbl
    assert rel.to_dicts() == [{"k": "a", "v": 1}, {"k": "b", "v": None}]
