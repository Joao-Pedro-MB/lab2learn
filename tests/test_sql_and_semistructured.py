"""Tests for Pillar 2 (DuckDB Analytical SQL, CPM, Pharmacovigilance) & Pillar 3 (XML/FHIR)."""

from __future__ import annotations

from lab2learn import datasets, semistructured, sql_lab


def test_null_not_in_trap_vs_not_exists() -> None:
    con = datasets.connect_mobility_duckdb()
    trap = sql_lab.query_pl(
        con,
        "SELECT cli_id FROM cliente WHERE cli_id NOT IN (SELECT motorista_indicado FROM corrida)",
    )
    safe = sql_lab.query_pl(
        con,
        "SELECT c.cli_id FROM cliente c "
        "WHERE NOT EXISTS (SELECT 1 FROM corrida r WHERE r.motorista_indicado = c.cli_id)",
    )
    assert len(trap) == 0
    assert len(safe) == 8


def test_explain_operators_captures_physical_nodes() -> None:
    con = datasets.connect_mobility_duckdb()
    ops = sql_lab.explain_operators(
        con,
        "SELECT c.segmento, COUNT(*) FROM cliente c "
        "JOIN corrida r ON c.cli_id = r.cli_id GROUP BY c.segmento",
        analyze=True,
    )
    assert len(ops) >= 1
    assert any(
        op in ops for op in ("HASH_JOIN", "HASH_GROUP_BY", "PERFECT_HASH_GROUP_BY", "SEQ_SCAN")
    )


def test_cpm_critical_path_and_delay_sensitivity() -> None:
    con = datasets.connect_mobility_duckdb()
    cpm = sql_lab.compute_cpm_schedule(con)
    assert cpm["ef"].max() == 17
    crit = set(cpm.filter(cpm["is_critical"])["id"].to_list())
    assert {"Começo", "Compra", "Produção", "Embalagem", "Transporte", "Fim"} == crit

    con.execute("UPDATE task SET duration_days = 6 WHERE id = 'Preparação'")
    cpm2 = sql_lab.compute_cpm_schedule(con)
    assert cpm2["ef"].max() == 19
    assert "Preparação" in set(cpm2.filter(cpm2["is_critical"])["id"].to_list())


def test_faers_disproportionality_signals_valid_cis() -> None:
    con = datasets.connect_nhanes_faers_duckdb()
    signals = sql_lab.compute_faers_safety_signals(con, min_cooccurrence=20, top_n=10)
    assert len(signals) == 10
    for sig in signals:
        assert sig.a_both >= 20
        assert sig.ror_ci95_low < sig.ror < sig.ror_ci95_high
        assert sig.prr > 0


def test_nutrition_duckdb_loads_cleanly() -> None:
    con = datasets.connect_nutrition_duckdb()
    row = con.execute("SELECT COUNT(*) FROM recipes_cropped").fetchone()
    assert row is not None and row[0] > 100


def test_xml_xpath_dron_pubchem_and_fhir_shredding() -> None:
    authors_xml = datasets.data_path("semistructured", "authors.xml")
    non_br = semistructured.eval_xpath(authors_xml, "//author[not(@country='Brazil')]/@name")
    assert len(non_br) == 7
    assert "Peter Baumann" in non_br

    pub_xml = datasets.data_path("semistructured", "publications.xml")
    pub_xsd = datasets.data_path("semistructured", "publications.xsd")
    is_valid, errs = semistructured.validate_xml_xsd(pub_xml, pub_xsd)
    assert isinstance(is_valid, bool)
    assert isinstance(errs, list)

    dron = semistructured.parse_dron_hierarchy()
    assert len(dron) > 1000
    assert any("warfarin" in n.name.lower() for n in dron)

    joined = semistructured.join_dron_pubchem_chebi()
    assert sum(1 for r in joined if r["dron_match"] is not None) >= 50

    fhir_con = semistructured.shred_fhir_bundles_to_duckdb()
    n_pat = fhir_con.execute("SELECT COUNT(*) FROM fhir_patient").fetchone()
    n_enc = fhir_con.execute("SELECT COUNT(*) FROM fhir_encounter").fetchone()
    n_obs = fhir_con.execute("SELECT COUNT(*) FROM fhir_observation").fetchone()
    assert n_pat is not None and n_pat[0] == 4
    assert n_enc is not None and n_enc[0] >= 40
    assert n_obs is not None and n_obs[0] >= 50
