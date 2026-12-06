"""Semi-structured XML/XSD/XPath ontology pipelines and HL7 FHIR R4 JSON shredding."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
from lxml import etree  # ty: ignore[missing-module-member]

from lab2learn.datasets import data_path


def validate_xml_xsd(xml_path: Path, xsd_path: Path) -> tuple[bool, list[str]]:
    """Validate an XML document against an XSD 1.0 schema using lxml."""
    schema_doc = etree.parse(str(xsd_path))
    schema = etree.XMLSchema(schema_doc)
    xml_doc = etree.parse(str(xml_path))
    is_valid = bool(schema.validate(xml_doc))
    errors = [str(err) for err in schema.error_log]
    return is_valid, errors


def eval_xpath(xml_path: Path, xpath_expr: str) -> list[Any]:
    """Evaluate an XPath expression on an XML document and return normalized Python values."""
    tree = etree.parse(str(xml_path))
    result = tree.xpath(xpath_expr)
    if not isinstance(result, list):
        return [result]
    normalized: list[Any] = []
    for item in result:
        if isinstance(item, etree._Element):
            normalized.append("".join(item.itertext()).strip())
        else:
            normalized.append(item)
    return normalized


@dataclass(frozen=True)
class DronDrugNode:
    """Flattened recursive DRON ontology entry with ancestry path."""

    dron_id: str
    name: str
    depth: int
    parent_name: str | None
    ancestors: tuple[str, ...]


def parse_dron_hierarchy(dron_xml_path: Path | None = None) -> list[DronDrugNode]:
    """Recursively traverse the nested `<drug>` hierarchy in DRON XML."""
    path = dron_xml_path or data_path("faers", "dron.xml")
    root = etree.parse(str(path)).getroot()
    nodes: list[DronDrugNode] = []

    def _walk(elem: etree._Element, depth: int, ancestors: tuple[str, ...]) -> None:
        if elem.tag == "drug":
            dron_id = (elem.get("id") or "").strip()
            name = (elem.get("name") or elem.findtext("name") or "").strip()
            if name:
                nodes.append(
                    DronDrugNode(
                        dron_id=dron_id,
                        name=name,
                        depth=depth,
                        parent_name=ancestors[-1] if ancestors else None,
                        ancestors=ancestors,
                    )
                )
                next_ancestors = (*ancestors, name)
            else:
                next_ancestors = ancestors
            for child in elem:
                if child.tag == "drug":
                    _walk(child, depth + 1, next_ancestors)
        else:
            for child in elem:
                _walk(child, depth, ancestors)

    _walk(root, 0, ())
    return nodes


def join_dron_pubchem_chebi(
    dron_xml_path: Path | None = None,
    pubchem_xml_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Cross-XML join linking PubChem/ChEBI synonyms with DRON ontology classes."""
    dron_nodes = parse_dron_hierarchy(dron_xml_path)
    dron_by_lower: dict[str, DronDrugNode] = {}
    for node in dron_nodes:
        dron_by_lower.setdefault(node.name.lower(), node)

    pub_path = pubchem_xml_path or data_path("semistructured", "pubchem_chebi_synonyms.xml")
    root = etree.parse(str(pub_path)).getroot()

    matches: list[dict[str, Any]] = []
    # Support both <Information> blocks and <compound>/<synonym> structures
    for info in root.xpath(".//Information"):
        cid = (info.findtext("CID") or "").strip()
        synonyms = [s.text.strip() for s in info.findall("Synonym") if s.text and s.text.strip()]
        chebi_codes = [s for s in synonyms if s.upper().startswith("CHEBI:")]
        matched_node: DronDrugNode | None = None
        matched_syn: str | None = None
        for syn in synonyms:
            cand = dron_by_lower.get(syn.lower())
            if cand is not None:
                matched_node = cand
                matched_syn = syn
                break
        if chebi_codes:
            matches.append(
                {
                    "cid": cid,
                    "chebi": chebi_codes[0],
                    "first_synonym": synonyms[0] if synonyms else "",
                    "synonym_count": len(synonyms),
                    "dron_match": matched_node.name if matched_node else None,
                    "dron_parent": matched_node.parent_name if matched_node else None,
                    "dron_depth": matched_node.depth if matched_node else None,
                    "matched_via": matched_syn,
                }
            )
    return matches


def shred_fhir_bundles_to_duckdb(
    fhir_dir: Path | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
) -> duckdb.DuckDBPyConnection:
    """Shred nested Synthea HL7 FHIR R4 JSON Bundles into normalized DuckDB star tables."""
    folder = fhir_dir or data_path("semistructured", "fhir_bundles")
    db = con if con is not None else duckdb.connect(":memory:")

    patients: list[tuple[Any, ...]] = []
    encounters: list[tuple[Any, ...]] = []
    conditions: list[tuple[Any, ...]] = []
    medications: list[tuple[Any, ...]] = []
    observations: list[tuple[Any, ...]] = []

    for bundle_file in sorted(folder.glob("*.json")):
        bundle = json.loads(bundle_file.read_text(encoding="utf-8"))
        patient_id = ""
        for entry in bundle.get("entry", []):
            res = entry.get("resource", {})
            rtype = res.get("resourceType")
            if rtype == "Patient":
                patient_id = str(res.get("id", ""))
                name_obj = (res.get("name") or [{}])[0]
                given = " ".join(name_obj.get("given") or [])
                family = str(name_obj.get("family") or "")
                addr = (res.get("address") or [{}])[0]
                patients.append(
                    (
                        patient_id,
                        f"{given} {family}".strip(),
                        res.get("gender"),
                        res.get("birthDate"),
                        addr.get("city"),
                        addr.get("state"),
                    )
                )
            elif rtype == "Encounter":
                enc_id = str(res.get("id", ""))
                enc_class = (res.get("class") or {}).get("code")
                enc_type = ((res.get("type") or [{}])[0]).get("text")
                period = res.get("period") or {}
                reason_list = res.get("reasonCode") or []
                reason = None
                if reason_list:
                    coding = (reason_list[0].get("coding") or [{}])[0]
                    reason = coding.get("display") or reason_list[0].get("text")
                encounters.append(
                    (
                        enc_id,
                        patient_id,
                        enc_class,
                        enc_type,
                        period.get("start"),
                        period.get("end"),
                        reason,
                    )
                )
            elif rtype == "Condition":
                code_obj = res.get("code") or {}
                coding = (code_obj.get("coding") or [{}])[0]
                clin_status = ((res.get("clinicalStatus") or {}).get("coding") or [{}])[0].get(
                    "code"
                )
                conditions.append(
                    (
                        str(res.get("id", "")),
                        patient_id,
                        coding.get("code"),
                        coding.get("display") or code_obj.get("text"),
                        clin_status,
                        res.get("onsetDateTime"),
                    )
                )
            elif rtype == "MedicationRequest":
                med_obj = res.get("medicationCodeableConcept") or {}
                coding = (med_obj.get("coding") or [{}])[0]
                medications.append(
                    (
                        str(res.get("id", "")),
                        patient_id,
                        coding.get("code"),
                        coding.get("display") or med_obj.get("text"),
                        res.get("status"),
                        res.get("authoredOn"),
                    )
                )
            elif rtype == "Observation":
                code_obj = res.get("code") or {}
                coding = (code_obj.get("coding") or [{}])[0]
                vq = res.get("valueQuantity") or {}
                val_num = vq.get("value")
                unit = vq.get("unit")
                observations.append(
                    (
                        str(res.get("id", "")),
                        patient_id,
                        coding.get("code"),
                        coding.get("display") or code_obj.get("text"),
                        float(val_num) if val_num is not None else None,
                        unit,
                        res.get("effectiveDateTime"),
                    )
                )

    db.execute(
        """
        CREATE OR REPLACE TABLE fhir_patient (
            patient_id VARCHAR, full_name VARCHAR, gender VARCHAR,
            birth_date VARCHAR, city VARCHAR, state VARCHAR
        );
        CREATE OR REPLACE TABLE fhir_encounter (
            encounter_id VARCHAR, patient_id VARCHAR, enc_class VARCHAR,
            enc_type VARCHAR, start_ts TIMESTAMP, end_ts TIMESTAMP, reason VARCHAR
        );
        CREATE OR REPLACE TABLE fhir_condition (
            condition_id VARCHAR, patient_id VARCHAR, snomed_code VARCHAR,
            display VARCHAR, clinical_status VARCHAR, onset_ts TIMESTAMP
        );
        CREATE OR REPLACE TABLE fhir_medication (
            med_req_id VARCHAR, patient_id VARCHAR, rxnorm_code VARCHAR,
            display VARCHAR, status VARCHAR, authored_ts TIMESTAMP
        );
        CREATE OR REPLACE TABLE fhir_observation (
            obs_id VARCHAR, patient_id VARCHAR, loinc_code VARCHAR,
            display VARCHAR, value_num DOUBLE, unit VARCHAR, effective_ts TIMESTAMP
        );
        """
    )
    if patients:
        db.executemany("INSERT INTO fhir_patient VALUES (?, ?, ?, ?, ?, ?)", patients)
    if encounters:
        db.executemany("INSERT INTO fhir_encounter VALUES (?, ?, ?, ?, ?, ?, ?)", encounters)
    if conditions:
        db.executemany("INSERT INTO fhir_condition VALUES (?, ?, ?, ?, ?, ?)", conditions)
    if medications:
        db.executemany("INSERT INTO fhir_medication VALUES (?, ?, ?, ?, ?, ?)", medications)
    if observations:
        db.executemany("INSERT INTO fhir_observation VALUES (?, ?, ?, ?, ?, ?, ?)", observations)
    return db
