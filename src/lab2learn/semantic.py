"""Semantic Web RDF/OWL biomedical knowledge graph, SPARQL 1.1 runner, and RDFS entailment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from lab2learn.semistructured import join_dron_pubchem_chebi, parse_dron_hierarchy

LAB = Namespace("https://lab2learn.org/onto#")
DRUG = Namespace("https://lab2learn.org/drug/")
MESH = Namespace("https://id.nlm.nih.gov/mesh/")
DBR = Namespace("https://dbpedia.org/resource/")
DBO = Namespace("https://dbpedia.org/ontology/")


def _slug(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in text.strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "Entity"


def build_biomedical_rdf_graph(
    dron_xml_path: Path | None = None,
    pubchem_xml_path: Path | None = None,
    max_dron_nodes: int = 350,
) -> Graph:
    """Build a self-contained biomedical + literary RDF/OWL Knowledge Graph (~1,500+ triples).

    Integrates:
      1. DRON Drug Ontology class hierarchy (`rdfs:subClassOf` chains)
      2. PubChem / ChEBI chemical cross-references (`owl:sameAs` & synonyms)
      3. NIH MeSH Pharmacological Actions & Cardiovascular/GI adverse safety axioms
      4. Classic DBpedia literary/civic subgraph (from lab06-sparql) for offline execution
    """
    g = Graph()
    g.bind("lab", LAB)
    g.bind("drug", DRUG)
    g.bind("mesh", MESH)
    g.bind("dbr", DBR)
    g.bind("dbo", DBO)
    g.bind("owl", OWL)
    g.bind("rdfs", RDFS)

    # Core TBox ontology axioms
    for cls_name, parent in [
        ("TherapeuticAgent", None),
        ("Analgesic", "TherapeuticAgent"),
        ("NSAID", "Analgesic"),
        ("AntiplateletAgent", "TherapeuticAgent"),
        ("Antibiotic", "TherapeuticAgent"),
        ("Fluoroquinolone", "Antibiotic"),
        ("CardiovascularAgent", "TherapeuticAgent"),
        ("AdverseEvent", None),
        ("CardiovascularEvent", "AdverseEvent"),
        ("GastrointestinalEvent", "AdverseEvent"),
        ("NeurologicEvent", "AdverseEvent"),
    ]:
        cls_uri = LAB[cls_name]
        g.add((cls_uri, RDF.type, OWL.Class))
        g.add((cls_uri, RDFS.label, Literal(cls_name, lang="en")))
        if parent:
            g.add((cls_uri, RDFS.subClassOf, LAB[parent]))

    g.add((LAB.causesEvent, RDF.type, OWL.ObjectProperty))
    g.add((LAB.causesEvent, RDFS.domain, LAB.TherapeuticAgent))
    g.add((LAB.causesEvent, RDFS.range, LAB.AdverseEvent))
    g.add((LAB.treatsCondition, RDF.type, OWL.ObjectProperty))
    g.add((LAB.hasPharmacologicalAction, RDF.type, OWL.ObjectProperty))
    g.add((LAB.interactsWith, RDF.type, OWL.SymmetricProperty))

    # Curated high-value clinical drugs + MeSH actions + adverse safety triples
    curated_drugs: list[tuple[str, str, list[str], list[str], list[str], str]] = [
        (
            "Aspirin",
            "CHEBI:15365",
            ["NSAID", "AntiplateletAgent"],
            ["Anti-Inflammatory_Agents_Non-Steroidal", "Platelet_Aggregation_Inhibitors"],
            ["Gastrointestinal_Hemorrhage", "Peptic_Ulcer"],
            "Acetylsalicylic Acid",
        ),
        (
            "Ibuprofen",
            "CHEBI:5855",
            ["NSAID"],
            ["Anti-Inflammatory_Agents_Non-Steroidal", "Cyclooxygenase_Inhibitors"],
            ["Gastrointestinal_Hemorrhage", "Myocardial_Infarction", "Acute_Kidney_Injury"],
            "Ibuprofen",
        ),
        (
            "Naproxen",
            "CHEBI:7476",
            ["NSAID"],
            ["Anti-Inflammatory_Agents_Non-Steroidal"],
            ["Gastrointestinal_Hemorrhage", "Hypertension"],
            "Naproxen",
        ),
        (
            "Celecoxib",
            "CHEBI:41423",
            ["NSAID"],
            ["Cyclooxygenase_2_Inhibitors"],
            ["Myocardial_Infarction", "Thrombosis"],
            "Celecoxib",
        ),
        (
            "Acetaminophen",
            "CHEBI:46195",
            ["Analgesic"],
            ["Analgesics_Non-Narcotic"],
            ["Hepatotoxicity"],
            "Paracetamol",
        ),
        (
            "Ofloxacin",
            "CHEBI:7731",
            ["Fluoroquinolone"],
            ["Anti-Bacterial_Agents", "Topoisomerase_II_Inhibitors"],
            ["Tendon_Rupture", "QT_Prolongation"],
            "Ofloxacin",
        ),
        (
            "Ciprofloxacin",
            "CHEBI:100241",
            ["Fluoroquinolone"],
            ["Anti-Bacterial_Agents"],
            ["Tendon_Rupture", "Neuropathy"],
            "Ciprofloxacin",
        ),
        (
            "Warfarin",
            "CHEBI:10033",
            ["CardiovascularAgent"],
            ["Anticoagulants"],
            ["Gastrointestinal_Hemorrhage"],
            "Warfarin",
        ),
    ]
    event_classes = {
        "Gastrointestinal_Hemorrhage": "GastrointestinalEvent",
        "Peptic_Ulcer": "GastrointestinalEvent",
        "Myocardial_Infarction": "CardiovascularEvent",
        "Hypertension": "CardiovascularEvent",
        "Thrombosis": "CardiovascularEvent",
        "QT_Prolongation": "CardiovascularEvent",
        "Acute_Kidney_Injury": "AdverseEvent",
        "Hepatotoxicity": "AdverseEvent",
        "Tendon_Rupture": "AdverseEvent",
        "Neuropathy": "NeurologicEvent",
    }
    for ev_slug, ev_cls in event_classes.items():
        ev_uri = MESH[ev_slug]
        g.add((ev_uri, RDF.type, LAB[ev_cls]))
        g.add((ev_uri, RDFS.label, Literal(ev_slug.replace("_", " "), lang="en")))

    for name, chebi, classes, actions, events, synonym in curated_drugs:
        d_uri = DRUG[name]
        for c in classes:
            g.add((d_uri, RDF.type, LAB[c]))
        g.add((d_uri, RDFS.label, Literal(name, lang="en")))
        g.add((d_uri, LAB.synonym, Literal(synonym, lang="en")))
        g.add((d_uri, LAB.chebiId, Literal(chebi, datatype=XSD.string)))
        for act in actions:
            a_uri = MESH[act]
            g.add((a_uri, RDFS.label, Literal(act.replace("_", " "), lang="en")))
            g.add((d_uri, LAB.hasPharmacologicalAction, a_uri))
        for ev in events:
            g.add((d_uri, LAB.causesEvent, MESH[ev]))

    # Explicit owl:sameAs alias + drug-drug interaction
    g.add((DRUG["Acetylsalicylic_Acid"], OWL.sameAs, DRUG["Aspirin"]))
    g.add((DRUG["Acetylsalicylic_Acid"], RDFS.label, Literal("Acetylsalicylic Acid", lang="en")))
    g.add((DRUG["Warfarin"], LAB.interactsWith, DRUG["Aspirin"]))
    g.add((DRUG["Warfarin"], LAB.interactsWith, DRUG["Ibuprofen"]))

    # Ingest real DRON hierarchy slice from data/faers/dron.xml
    dron_nodes = parse_dron_hierarchy(dron_xml_path)[:max_dron_nodes]
    for node in dron_nodes:
        uri = DRUG[f"DRON_{_slug(node.name)}"]
        g.add((uri, RDF.type, OWL.Class))
        g.add((uri, RDFS.label, Literal(node.name, lang="en")))
        g.add((uri, LAB.dronDepth, Literal(node.depth, datatype=XSD.integer)))
        if node.parent_name:
            parent_uri = DRUG[f"DRON_{_slug(node.parent_name)}"]
            g.add((uri, RDFS.subClassOf, parent_uri))

    # Ingest PubChem-ChEBI cross-links
    for rec in join_dron_pubchem_chebi(dron_xml_path, pubchem_xml_path)[:60]:
        if rec["dron_match"]:
            d_uri = DRUG[f"DRON_{_slug(rec['dron_match'])}"]
            g.add((d_uri, LAB.chebiId, Literal(rec["chebi"], datatype=XSD.string)))

    # Classic DBpedia literary/civic subgraph (from legacy lab06-sparql, now 100% offline-ready!)
    g.add((DBR.Gunter_Grass, RDF.type, DBO.Writer))
    g.add((DBR.Gunter_Grass, DBO.language, DBR.German_language))
    g.add((DBR.The_Tin_Drum, RDF.type, DBO.Book))
    g.add((DBR.The_Tin_Drum, DBO.author, DBR.Gunter_Grass))
    g.add((DBR.The_Tin_Drum, DBO.translator, DBR.Ralph_Manheim))
    g.add((DBR.Cat_and_Mouse, RDF.type, DBO.Book))
    g.add((DBR.Cat_and_Mouse, DBO.author, DBR.Gunter_Grass))
    g.add((DBR.Cat_and_Mouse, DBO.translator, DBR.Ralph_Manheim))
    g.add((DBR.Franz_Kafka, RDF.type, DBO.Writer))
    g.add((DBR.Franz_Kafka, DBO.language, DBR.German_language))
    g.add((DBR.The_Trial, RDF.type, DBO.Book))
    g.add((DBR.The_Trial, DBO.author, DBR.Franz_Kafka))

    g.add((DBR.Paris, RDF.type, DBO.City))
    g.add((DBR.Paris, DBO.leader, DBR.Anne_Hidalgo))
    g.add((DBR.Paris, DBO.leaderParty, DBR.Socialist_Party_France))
    g.add((DBR.Anne_Hidalgo, DBO.birthPlace, DBR.San_Fernando))
    g.add((DBR.Lille, RDF.type, DBO.City))
    g.add((DBR.Lille, DBO.leader, DBR.Martine_Aubry))
    g.add((DBR.Lille, DBO.leaderParty, DBR.Socialist_Party_France))
    g.add((DBR.Martine_Aubry, DBO.birthPlace, DBR.Paris))
    g.add((DBR.Lyon, RDF.type, DBO.City))
    g.add((DBR.Lyon, DBO.leader, DBR.Gregory_Doucet))
    g.add((DBR.Gregory_Doucet, DBO.birthPlace, DBR.Paris))

    return g


def sparql_select(graph: Graph, query: str) -> list[dict[str, Any]]:
    """Run a SPARQL 1.1 SELECT query and return a list of clean Python dictionaries."""
    qres = graph.query(query)
    vars_list = [str(v) for v in (qres.vars or [])]
    rows: list[dict[str, Any]] = []
    for row in qres:
        rec: dict[str, Any] = {}
        for var_name, val in zip(vars_list, row, strict=True):
            if val is None:
                rec[var_name] = None
            elif isinstance(val, Literal):
                rec[var_name] = val.toPython()
            elif isinstance(val, URIRef):
                s = str(val)
                rec[var_name] = s.rsplit("#", 1)[-1].rsplit("/", 1)[-1]
            else:
                rec[var_name] = str(val)
        rows.append(rec)
    return rows


def materialize_rdfs_owl_closure(graph: Graph) -> tuple[Graph, int]:
    """Forward-chaining RDFS + core OWL-RL closure (subClassOf, domain/range, symmetric, sameAs).

    Returns `(entailed_graph, newly_inferred_triple_count)`.
    """
    entailed = Graph()
    for prefix, ns in graph.namespaces():
        entailed.bind(prefix, ns)
    for triple in graph:
        entailed.add(triple)

    initial_count = len(entailed)
    changed = True
    while changed:
        changed = False
        to_add: set[tuple[Any, Any, Any]] = set()

        # 1. Transitive rdfs:subClassOf
        sub_pairs = list(entailed.triples((None, RDFS.subClassOf, None)))
        for c1, _, c2 in sub_pairs:
            for _, _, c3 in entailed.triples((c2, RDFS.subClassOf, None)):
                if c1 != c3 and (c1, RDFS.subClassOf, c3) not in entailed:
                    to_add.add((c1, RDFS.subClassOf, c3))

        # 2. Class membership propagation: (x rdf:type C1) & (C1 subClassOf C2) => (x rdf:type C2)
        for x, _, c1 in list(entailed.triples((None, RDF.type, None))):
            for _, _, c2 in entailed.triples((c1, RDFS.subClassOf, None)):
                if (x, RDF.type, c2) not in entailed:
                    to_add.add((x, RDF.type, c2))

        # 3. Domain & Range entailment
        for prop, _, dom in list(entailed.triples((None, RDFS.domain, None))):
            for s, _, _ in entailed.triples((None, prop, None)):
                if (s, RDF.type, dom) not in entailed:
                    to_add.add((s, RDF.type, dom))
        for prop, _, rng in list(entailed.triples((None, RDFS.range, None))):
            for _, _, o in entailed.triples((None, prop, None)):
                if isinstance(o, URIRef) and (o, RDF.type, rng) not in entailed:
                    to_add.add((o, RDF.type, rng))

        # 4. owl:SymmetricProperty
        for prop, _, _ in list(entailed.triples((None, RDF.type, OWL.SymmetricProperty))):
            for s, _, o in entailed.triples((None, prop, None)):
                if isinstance(o, URIRef) and (o, prop, s) not in entailed:
                    to_add.add((o, prop, s))

        # 5. owl:sameAs symmetry & property copy (limited to non-meta predicates)
        for a, _, b in list(entailed.triples((None, OWL.sameAs, None))):
            if (b, OWL.sameAs, a) not in entailed:
                to_add.add((b, OWL.sameAs, a))
            for _, p, o in entailed.triples((b, None, None)):
                if p != OWL.sameAs and (a, p, o) not in entailed:
                    to_add.add((a, p, o))

        if to_add:
            for t in to_add:
                entailed.add(t)
            changed = True

    return entailed, len(entailed) - initial_count
