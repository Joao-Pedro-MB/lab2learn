"""Deterministically build and pre-execute all 12 lab2learn v2.0 curriculum notebooks."""

from __future__ import annotations

import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from _nb_helpers import execute_and_save_notebook  # noqa: E402
from _nb_pillar1_algebra import (  # noqa: E402
    nb_01_er_and_relational_algebra,
    nb_02_route_reconciliation_and_optimizer,
)
from _nb_pillar2_sql import (  # noqa: E402
    nb_03_modern_sql_windows_and_null_traps,
    nb_04_recursive_hierarchies_and_cpm,
    nb_05_pharmacovigilance_nhanes_and_faers,
)
from _nb_pillar3_4_xml_graphs import (  # noqa: E402
    nb_06_xml_xpath_and_fhir_shredding,
    nb_07_property_graphs_cypher_vs_sql,
    nb_08_sql_to_network_and_biomedical_graphs,
)
from _nb_pillar5_6_7_semantic_vec_agents import (  # noqa: E402
    nb_09_rdf_ontologies_and_sparql,
    nb_10_duckdb_vector_db_and_hybrid_rag,
    nb_11_missing_data_rules_and_clinical_ml,
    nb_12_neuro_symbolic_agents,
)

REPO_ROOT = SCRIPTS_DIR.parent

BUILDERS = [
    nb_01_er_and_relational_algebra,
    nb_02_route_reconciliation_and_optimizer,
    nb_03_modern_sql_windows_and_null_traps,
    nb_04_recursive_hierarchies_and_cpm,
    nb_05_pharmacovigilance_nhanes_and_faers,
    nb_06_xml_xpath_and_fhir_shredding,
    nb_07_property_graphs_cypher_vs_sql,
    nb_08_sql_to_network_and_biomedical_graphs,
    nb_09_rdf_ontologies_and_sparql,
    nb_10_duckdb_vector_db_and_hybrid_rag,
    nb_11_missing_data_rules_and_clinical_ml,
    nb_12_neuro_symbolic_agents,
]


def main() -> int:
    t_total = time.perf_counter()
    for idx, builder in enumerate(BUILDERS, start=1):
        rel_path, nb = builder()
        out_path = REPO_ROOT / rel_path
        t0 = time.perf_counter()
        execute_and_save_notebook(nb, out_path)
        elapsed = time.perf_counter() - t0
        print(f"[{idx:02d}/{len(BUILDERS)}] Executed & saved {rel_path} ({elapsed:.2f}s)")

    print(
        f"\nAll {len(BUILDERS)} notebooks executed cleanly in {time.perf_counter() - t_total:.2f}s!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
