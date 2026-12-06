# Attribution & Dataset Notices

## Upstream Pedagogical Inspiration

This repository is an independent v2.0 modernization and expansion forked from
Prof. André Santanchè's IC-UNICAMP educational repository
[`santanche/lab2learn`](https://github.com/santanche/lab2learn), and draws
conceptual inspiration for its DuckDB vector search, clinical NER, Prolog/Datalog
symbolic reasoning, and multi-agent Text-to-SQL modules from Prof. Santanchè's
companion repository [`santanche/llm2learn`](https://github.com/santanche/llm2learn).

All v2.0 Python (`src/lab2learn/`), TypeScript (`web/`), notebook generators
(`scripts/`), and test suites (`tests/`) are clean-room implementations authored
specifically for this fork.

---

## Bundled Open-Science & Public Datasets (`data/`)

| Directory | Dataset / Source | Citation & Terms |
| :--- | :--- | :--- |
| `data/nhanes/` | CDC National Health and Nutrition Examination Survey (NHANES 2005–2006 & 2013–2014) | U.S. Centers for Disease Control and Prevention (CDC) — Public Domain. Hematology fishbone curation based on Patrícia Raia Nogueira Cavoto & IC-UNICAMP labs. |
| `data/faers/` | FDA Adverse Event Reporting System (FAERS 2017) & Drug Ontology (DRON) | U.S. Food and Drug Administration (Public Domain / CC0) and Drug Ontology (CC BY). |
| `data/semistructured/fhir_bundles/` & `data/clinical_ml/synthea_emergency_ml.csv` | Synthea Synthetic Patient Population Simulator (HL7 FHIR R4 & CSV) | The MITRE Corporation — Apache-2.0 License (`https://github.com/synthetichealth/synthea`). |
| `data/semistructured/pubchem_*.xml` | NCBI PubChem & EMBL-EBI ChEBI | U.S. National Library of Medicine (Public Domain) & ChEBI (CC BY 4.0). |
| `data/networks/symptoms_disease_*.csv` | Human Symptoms–Disease Network | Zhou, X., Menche, J., Barabási, A.-L., & Sharma, A. (2014). *Human symptoms–disease network*. Nature Communications, 5, 4212. `https://doi.org/10.1038/ncomms5212` (CC BY). |
| `data/networks/zachary_karate*.csv` | Zachary's Karate Club Network | Zachary, W. W. (1977). *An Information Flow Model for Conflict and Fission in Small Groups*. Journal of Anthropological Research, 33(4), 452–473. |
| `data/health_kg/rotmensch_disease_symptoms.csv` | Health Knowledge Graph (MIT Clinical ML / BIDMC) | Rotmensch, M., Halpern, Y., Tlimat, A., Horng, S., & Sontag, D. (2017). *Learning a Health Knowledge Graph from Electronic Medical Records*. Scientific Reports, 7, 5994. `https://doi.org/10.1038/s41598-017-05778-z` (CC BY 4.0). |
| `data/clinical_ml/heart_failure_clinical_records.csv` | Heart Failure Clinical Records (UCI #519) | Chicco, D., & Jurman, G. (2020). *Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone*. BMC Medical Informatics and Decision Making, 20, 16. `https://doi.org/10.1186/s12911-020-1023-5` (CC BY 4.0). |
| `data/clinical_ml/heart_c.csv` | UCI Cleveland Heart Disease Dataset | Detrano, R. et al. (1989) via UCI Machine Learning Repository (CC BY 4.0). |
| `data/clinical_ml/cabot_clinical_cases.json` | Clinical Vignettes & Case Teaching in Medicine | Adapted from Richard C. Cabot, *Case Teaching in Medicine* (1906, Public Domain) plus original clinical triage test cases. |
| `data/nutrition/` | USDA WWEIA / FCID Food Commodity Intake Database | U.S. Department of Agriculture / EPA — Public Domain. |
| `data/mobility/` | Taxi ISA, Estradas, Bookmarks & Schedule schemas | Enriched from classic IC-UNICAMP database exercises (Prof. Geovane Cayres Magalhães & Prof. André Santanchè). |
