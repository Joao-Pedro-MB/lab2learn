"""Verification tests for all 12 pre-executed curriculum notebooks & dataset integrity."""

from __future__ import annotations

from pathlib import Path

import nbformat
import pytest

from lab2learn import datasets

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_NOTEBOOKS = [
    "notebooks/01_modeling_and_algebra/01_er_modeling_and_relational_algebra.ipynb",
    "notebooks/01_modeling_and_algebra/02_route_reconciliation_and_optimizer_laws.ipynb",
    "notebooks/02_analytical_sql/01_modern_sql_windows_and_null_traps.ipynb",
    "notebooks/02_analytical_sql/02_recursive_hierarchies_and_dag_scheduling.ipynb",
    "notebooks/02_analytical_sql/03_pharmacovigilance_nhanes_and_faers.ipynb",
    "notebooks/03_semistructured_xml_fhir/01_xml_xpath_ontologies_and_fhir_shredding.ipynb",
    "notebooks/04_graphs_and_networks/01_property_graphs_cypher_vs_sql.ipynb",
    "notebooks/04_graphs_and_networks/02_sql_to_network_and_biomedical_graphs.ipynb",
    "notebooks/05_semantic_web_sparql/01_rdf_ontologies_and_sparql_reasoning.ipynb",
    "notebooks/06_vector_db_and_clinical_ml/01_duckdb_vector_search_and_hybrid_rag.ipynb",
    "notebooks/06_vector_db_and_clinical_ml/02_missing_data_association_rules_and_clinical_ml.ipynb",
    "notebooks/07_neuro_symbolic_agents/01_text_to_sql_and_clinical_pubsub_agents.ipynb",
]


def test_dataset_audit_and_size_budget() -> None:
    audits = datasets.verify_all_datasets()
    assert len(audits) == 8
    total_mb = sum(a.total_bytes for a in audits) / (1024 * 1024)
    assert total_mb < 12.0


@pytest.mark.parametrize("rel_path", EXPECTED_NOTEBOOKS)
def test_notebook_pre_executed_without_errors(rel_path: str) -> None:
    nb_path = REPO_ROOT / rel_path
    assert nb_path.is_file(), f"Missing notebook: {rel_path}"
    nb = nbformat.read(nb_path, as_version=4)

    # Verify Colab badge targets /blob/master/
    first_md = nb.cells[0].source
    assert "/blob/master/" in first_md

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 4
    for cell in code_cells:
        assert cell.execution_count is not None, f"Un-executed cell in {rel_path}"
        for out in cell.outputs:
            assert out.output_type != "error", f"Error output in {rel_path}: {out}"
    # Verify self-grading PASS output appears in every notebook
    all_stdout = "\n".join(
        out.get("text", "") for c in code_cells for out in c.outputs if out.output_type == "stream"
    )
    assert "[PASS]" in all_stdout, f"No passing graded exercise output found in {rel_path}"
