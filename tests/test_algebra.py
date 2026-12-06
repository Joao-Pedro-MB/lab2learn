"""Tests for Pillar 1: Glass-box Relational Algebra engine, Division, Equivalence & SQL compiler."""

from __future__ import annotations

import pytest

from lab2learn import algebra, datasets


def test_selection_projection_and_set_deduplication() -> None:
    env = algebra.load_taxi_relations()
    rel, trace = algebra.evaluate_ra("π marca (σ ano_fab >= 2023 (taxi))", env)
    assert rel.columns == ("marca",)
    assert {r[0] for r in rel.rows} == {"BYD", "Toyota", "Volkswagen"}
    assert trace.row_count == 3


def test_relational_division_matches_five_primitive_expansion() -> None:
    env = algebra.load_taxi_relations()
    direct = "(π cli_id, modelo (corrida ⨝ taxi)) ÷ (π modelo (σ marca = 'Ford' (taxi)))"
    expanded = (
        "π cli_id (corrida ⨝ taxi) − "
        "π cli_id (((π cli_id (corrida ⨝ taxi)) ⨯ (π modelo (σ marca = 'Ford' (taxi)))) "
        "− (π cli_id, modelo (corrida ⨝ taxi)))"
    )
    eq, r1, r2 = algebra.check_equivalence(direct, expanded, env)
    assert eq
    assert {r[0] for r in r1.rows} == {93, 345, 1755}
    assert r1.equivalent_to(r2)


def test_compiled_division_sql_matches_duckdb() -> None:
    env = algebra.load_taxi_relations()
    expr = "(π cli_id, modelo (corrida ⨝ taxi)) ÷ (π modelo (σ marca = 'Ford' (taxi)))"
    rel, _ = algebra.evaluate_ra(expr, env)
    sql = algebra.compile_to_sql(expr, env)
    con = datasets.connect_mobility_duckdb()
    duck_rows = set(con.execute(sql).fetchall())
    assert duck_rows == set(rel.rows)


def test_antijoin_finds_idle_taxis_and_inactive_clients() -> None:
    env = algebra.load_taxi_relations()
    idle, _ = algebra.evaluate_ra("π placa (taxi ▷ corrida)", env)
    assert {r[0] for r in idle.rows} == {"KJH2345", "KKK6569"}
    inactive, _ = algebra.evaluate_ra("π nome (cliente ▷ corrida)", env)
    assert {r[0] for r in inactive.rows} == {"Melissa"}


def test_antiviral_division_plus_antijoin() -> None:
    env = algebra.load_antiviral_relations()
    expr = (
        "((π composto, virus_id (tratamento)) ÷ (π virus_id (σ hemorragico = 'sim' (virus)))) "
        "▷ contraindicacao"
    )
    rel, _ = algebra.evaluate_ra(expr, env)
    assert rel.rows == frozenset({("Remdesivir",)})


def test_estradas_route_reconciliation_catches_detour_and_order_swap() -> None:
    env = algebra.load_estradas_relations()
    common = "(π traj_id (trajeto_a)) ∩ (π traj_id (trajeto_b))"
    sa = f"π traj_id, ordem, est_id (({common}) ⨝ segmento_a)"
    sb = f"π traj_id, ordem, est_id (({common}) ⨝ segmento_b)"
    diff = f"π traj_id ((({sa}) − ({sb})) ∪ (({sb}) − ({sa})))"
    rel, _ = algebra.evaluate_ra(diff, env)
    assert {r[0] for r in rel.rows} == {"T2", "T3"}


def test_selection_pushdown_equivalence_and_cost_reduction() -> None:
    env = algebra.load_estradas_relations()
    u = "π nome, codigo, km (σ km > 90 (trajeto_a ⨝ segmento_a ⨝ estrada))"
    o = "π nome, codigo, km (((σ km > 90 (estrada)) ⨝ segmento_a) ⨝ trajeto_a)"
    eq, _, _ = algebra.check_equivalence(u, o, env)
    assert eq
    _, tu = algebra.evaluate_ra(u, env)
    _, to = algebra.evaluate_ra(o, env)
    assert to.total_intermediate_rows() < tu.total_intermediate_rows()


def test_projection_intersection_counterexample() -> None:
    a = algebra.Relation.from_rows("a", ("k", "v"), [("Ebola", 50), ("Marburg", 45)])
    b = algebra.Relation.from_rows("b", ("k", "v"), [("Ebola", 55), ("Marburg", 45)])
    r_wrong, _ = algebra.evaluate_ra("π k (a ∩ b)", {"a": a, "b": b})
    r_right, _ = algebra.evaluate_ra("(π k (a)) ∩ (π k (b))", {"a": a, "b": b})
    assert len(r_wrong) == 1
    assert len(r_right) == 2


def test_rename_and_error_handling() -> None:
    env = algebra.load_taxi_relations()
    ren, _ = algebra.evaluate_ra("ρ placa->plate (π placa (taxi))", env)
    assert ren.columns == ("plate",)
    with pytest.raises(KeyError):
        algebra.evaluate_ra("nonexistent_rel", env)
