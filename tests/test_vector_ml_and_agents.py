"""Tests for Pillar 6 (DuckDB Vector DB & Clinical ML) and Pillar 7 (Neuro-Symbolic Agents)."""

from __future__ import annotations

import numpy as np

from lab2learn import agents, clinical_ml, datasets, vector_db


def test_duckdb_health_kg_vector_similarity_and_rrf() -> None:
    con = vector_db.connect_health_vector_db()
    sim_close = vector_db.disease_pair_similarity(con, "heart attack", "angina")
    sim_far = vector_db.disease_pair_similarity(con, "heart attack", "cataracts")
    assert sim_close > 0.60
    assert sim_close > sim_far + 0.30

    neighbors = vector_db.similar_diseases(con, "heart attack", top_k=5)
    assert any(n["disease"] == "angina" for n in neighbors)

    uti_hits = vector_db.hybrid_rrf_diagnosis(
        con, ["blood in urine", "pain during urination", "fever", "flank pain"], top_k=3
    )
    assert "urinary tract infection" in [h["disease"] for h in uti_hits]


def test_glass_box_ivf_flat_recall_monotonic_to_exact() -> None:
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
    ivf = vector_db.GlassBoxIVFFlat(nlist=10, seed=42).fit(d_vecs)
    sweep = ivf.benchmark_nprobe_sweep(s_vecs[:30], top_k=10, nprobe_values=[1, 4, 10])
    assert sweep[0].recall_at_k < sweep[-1].recall_at_k
    assert sweep[-1].recall_at_k == 1.0


def test_missingness_recovery_and_unit_normalization() -> None:
    zdfs = datasets.load_zombie_missing()
    rep_mcar = clinical_ml.evaluate_missingness_recovery(
        zdfs["complete"], zdfs["mcar"], "weight", ["height", "gbc", "gs"], "MCAR"
    )
    rep_mar = clinical_ml.evaluate_missingness_recovery(
        zdfs["complete"], zdfs["mar"], "gbc", ["height", "weight"], "MAR"
    )
    assert rep_mcar.mean_imputed_std < rep_mcar.true_std
    assert rep_mar.mean_imputed_std < rep_mar.true_std
    # Normalized weights are in kg (~72 kg); MAR suffers >3x larger relative mean bias than MCAR
    assert 60.0 < rep_mcar.complete_case_mean < 85.0
    rel_bias_mcar = abs(rep_mcar.complete_case_mean - rep_mcar.true_mean) / rep_mcar.true_mean
    rel_bias_mar = abs(rep_mar.complete_case_mean - rep_mar.true_mean) / rep_mar.true_mean
    assert rel_bias_mar > rel_bias_mcar * 3.0


def test_apriori_rules_and_heart_failure_leakage() -> None:
    txs = [
        {"a", "b", "c"},
        {"a", "b", "c"},
        {"a", "b"},
        {"c", "d"},
        {"d"},
    ]
    rules = clinical_ml.mine_association_rules(txs, min_support=0.4, min_confidence=0.6)
    assert any(r.antecedent == ("a",) and r.consequent == ("b",) and r.lift > 1.5 for r in rules)

    hf = datasets.load_heart_failure()
    clean = clinical_ml.benchmark_heart_failure_models(hf, include_leaky_time=False)
    leaky = clinical_ml.benchmark_heart_failure_models(hf, include_leaky_time=True)
    assert (
        float(np.mean([m.roc_auc for m in leaky]))
        > float(np.mean([m.roc_auc for m in clean])) + 0.08
    )
    assert all(m.optimal_threshold < 0.50 for m in clean)


def test_text_to_sql_self_repair_and_readonly_guardrail() -> None:
    hdb = vector_db.connect_health_vector_db()
    res = agents.run_text_to_sql_pipeline(hdb, "What are the top symptoms of common cold?")
    assert res.succeeded
    assert res.attempts == 2
    assert len(res.rows) == 5

    ok_drop, _ = agents.validate_readonly_sql("DROP TABLE disease")
    ok_multi, _ = agents.validate_readonly_sql("SELECT 1; DELETE FROM disease")
    ok_sel, _ = agents.validate_readonly_sql("SELECT COUNT(*) FROM disease")
    assert not ok_drop and not ok_multi and ok_sel


def test_clinical_ner_negex_polysemy_prolog_and_pubsub() -> None:
    # Stratified Prolog negation-as-failure
    eng = agents.LogicEngine()
    eng.load_program(
        """
        bacteria(v_cholerae). bacteria(e_coli). bacteria(b_anthracis).
        gram_positive(b_anthracis).
        gram_negative(B) :- bacteria(B), \\+ gram_positive(B).
        """
    )
    assert {s["X"] for s in eng.query("gram_negative(X).")} == {"e_coli", "v_cholerae"}

    hdb = vector_db.connect_health_vector_db()
    cases = {c["case_id"]: c for c in datasets.load_cabot_cases()}

    rep1 = agents.run_clinical_pubsub_triage("cabot-1906-01", cases["cabot-1906-01"]["text"], hdb)
    assert "gi_bleeding_emergency" in rep1.symbolic_alerts
    assert "fever" in rep1.negated_terms

    rep2 = agents.run_clinical_pubsub_triage("cabot-1906-02", cases["cabot-1906-02"]["text"], hdb)
    assert "nsaid_contraindication" in rep2.symbolic_alerts

    rep3 = agents.run_clinical_pubsub_triage(
        "cabot-polysemy-03", cases["cabot-polysemy-03"]["text"], hdb
    )
    assert "common cold" not in rep3.affirmed_symptoms
    assert rep3.symbolic_alerts == ["routine_outpatient"]
