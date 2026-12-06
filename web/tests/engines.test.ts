import { describe, expect, it } from "vitest";
import {
	analyzeClinicalText,
	CABOT_PRESETS,
	evaluatePrologAlerts,
	runPubSubTriage,
	simulateTextToSQLRepair,
	validateReadonlySQL,
} from "../src/engines/agents.ts";
import { evaluateRA, RA_CHALLENGES, RA_PRESETS, relationsEqual } from "../src/engines/algebra.ts";
import {
	analyzeNetwork,
	computeBetweenness,
	computePageRank,
	NETWORK_PRESETS,
	projectBipartiteWeights,
	shortestPathBFS,
} from "../src/engines/graphs.ts";
import { cosineSimilarity, HEALTH_KG_DISEASES, hybridRRFSearch } from "../src/engines/vectordb.ts";

describe("Relational Algebra Engine & SQL Compiler", () => {
	it("evaluates selection and projection on Taxi preset", () => {
		const res = evaluateRA("π placa, modelo (σ marca = 'Ford' (taxi))", RA_PRESETS.taxi ?? {});
		expect(res.relation.columns).toEqual(["placa", "modelo"]);
		expect(res.relation.rows).toEqual([
			["DAE6534", "Fiesta"],
			["DKL7878", "Focus"],
		]);
		expect(res.sql).toContain("WHERE marca = 'Ford'");
	});

	it("computes exact Relational Division (÷) for universal Ford riders", () => {
		const res = evaluateRA(
			"(π cli_id, modelo (corrida ⨝ taxi)) ÷ (π modelo (σ marca = 'Ford' (taxi)))",
			RA_PRESETS.taxi ?? {},
		);
		expect(res.relation.rows).toEqual([[1755], [345], [93]]);
		expect(res.sql).toContain("NOT EXISTS");
	});

	it("evaluates Anti-Join (▷) for idle taxis", () => {
		const res = evaluateRA("π placa, modelo (taxi ▷ corrida)", RA_PRESETS.taxi ?? {});
		expect(res.relation.rows).toEqual([
			["KJH2345", "Civic"],
			["KLM1234", "Corolla"],
		]);
	});

	it("verifies all 4 built-in RA challenge puzzles pass against reference answers", () => {
		for (const ch of RA_CHALLENGES) {
			const env = RA_PRESETS[ch.preset] ?? {};
			const a = evaluateRA(ch.starterExpr, env);
			const b = evaluateRA(ch.referenceExpr, env);
			expect(relationsEqual(a.relation, b.relation)).toBe(true);
		}
	});

	it("reconciles Estradas route discrepancies (both detour T2 and order swap T3)", () => {
		const ch3 = RA_CHALLENGES[2];
		const res = evaluateRA(ch3?.referenceExpr ?? "", RA_PRESETS.estradas ?? {});
		expect(res.relation.rows).toEqual([["T2"], ["T3"]]);
	});

	it("finds safe broad-spectrum hemorrhagic antivirals (Remdesivir only)", () => {
		const ch4 = RA_CHALLENGES[3];
		const res = evaluateRA(ch4?.referenceExpr ?? "", RA_PRESETS.antiviral ?? {});
		expect(res.relation.rows).toEqual([["Remdesivir"]]);
	});

	it("supports rename (ρ) and set union/intersect/diff", () => {
		const res = evaluateRA(
			"(π traj_id (trajeto_a)) − (π traj_id (trajeto_b))",
			RA_PRESETS.estradas ?? {},
		);
		expect(res.relation.rows).toEqual([["T4"]]);
		const ren = evaluateRA("ρ id->traj_id (π traj_id (trajeto_a))", RA_PRESETS.estradas ?? {});
		expect(ren.relation.columns).toEqual(["traj_id"]);
	});

	it("throws descriptive syntax error on unknown relation", () => {
		expect(() => evaluateRA("missing_table", RA_PRESETS.taxi ?? {})).toThrow(/Unknown relation/);
	});
});

describe("Network Science & Property Graph Engine", () => {
	it("computes valid probability distribution PageRank summing to 1.0", () => {
		const preset = NETWORK_PRESETS.karate;
		if (!preset) throw new Error("missing karate");
		const pr = computePageRank(preset.nodes, preset.edges, preset.directed, 0.85);
		const sum = Object.values(pr).reduce((a, b) => a + b, 0);
		expect(sum).toBeCloseTo(1.0, 6);
		expect((pr.MrHi ?? 0) > (pr.M5 ?? 0)).toBe(true);
	});

	it("identifies bridge nodes via Brandes betweenness centrality", () => {
		const preset = NETWORK_PRESETS.symptoms;
		if (!preset) throw new Error("missing symptoms");
		const btw = computeBetweenness(preset.nodes, preset.edges);
		expect((btw.CHF ?? 0) > (btw.Alzheimer ?? 0)).toBe(true);
	});

	it("detects positive modularity communities on Karate Club", () => {
		const preset = NETWORK_PRESETS.karate;
		if (!preset) throw new Error("missing karate");
		const analysis = analyzeNetwork(preset, 0.85);
		expect(analysis.modularityQ).toBeGreaterThan(0.25);
	});

	it("finds BFS shortest path across Pharmacovigilance graph", () => {
		const preset = NETWORK_PRESETS.pharma;
		if (!preset) throw new Error("missing pharma");
		const path = shortestPathBFS(preset.nodes, preset.edges, "Ibuprofen", "Hepato");
		expect(path[0]).toBe("Ibuprofen");
		expect(path[path.length - 1]).toBe("Hepato");
		expect(path.length).toBe(4);
	});

	it("ranks Hgb ↔ HCT first across all NHANES bipartite projection modes", () => {
		for (const mode of ["raw", "newman", "cosine"] as const) {
			const rows = projectBipartiteWeights(mode);
			expect(rows[0]?.pair).toBe("HCT ↔ Hgb");
		}
	});
});

describe("Health Knowledge Graph Hybrid Vector RRF Engine", () => {
	it("scores heart attack closer to angina than to urinary tract infection", () => {
		const ha = HEALTH_KG_DISEASES.find((d) => d.name === "heart attack");
		const ang = HEALTH_KG_DISEASES.find((d) => d.name === "angina");
		const uti = HEALTH_KG_DISEASES.find((d) => d.name === "urinary tract infection");
		expect(cosineSimilarity(ha?.vec ?? [], ang?.vec ?? [])).toBeGreaterThan(
			cosineSimilarity(ha?.vec ?? [], uti?.vec ?? []),
		);
	});

	it("ranks cardiac conditions first for chest pain + chest pressure + sweating", () => {
		const hits = hybridRRFSearch(["chest pain", "chest pressure", "sweating"], 0.45);
		expect(["heart attack", "angina"]).toContain(hits[0]?.disease);
	});

	it("ranks urinary tract infection #1 for urinary symptoms", () => {
		const hits = hybridRRFSearch(["pain during urination", "blood in urine", "flank pain"], 0.4);
		expect(hits[0]?.disease).toBe("urinary tract infection");
	});

	it("ranks asthma top-2 for wheezing + coughing + shortness of breath", () => {
		const hits = hybridRRFSearch(["wheezing", "coughing", "shortness of breath"], 0.5);
		expect(hits.slice(0, 2).map((h) => h.disease)).toContain("asthma");
	});

	it("returns empty array when no symptoms are selected", () => {
		expect(hybridRRFSearch([], 0.5)).toEqual([]);
	});
});

describe("Neuro-Symbolic Clinical NER, Prolog Alerts & Text-to-SQL Guardrails", () => {
	it("detects negated findings on Cabot Case #1 without false fever/chest pain", () => {
		const c1 = CABOT_PRESETS[0];
		const res = runPubSubTriage(c1?.text ?? "");
		expect(res.affirmedSymptoms).toContain("vomiting blood");
		expect(res.negatedTerms).toContain("fever");
		expect(res.negatedTerms).toContain("chest pain");
		expect(res.prologAlerts).toContain("gi_bleeding_emergency");
	});

	it("filters environmental 'cold room' polysemy on Case #3", () => {
		const c3 = CABOT_PRESETS[2];
		const spans = analyzeClinicalText(c3?.text ?? "");
		expect(spans.some((s) => s.category === "polysemy_filtered")).toBe(true);
		const res = runPubSubTriage(c3?.text ?? "");
		expect(res.affirmedSymptoms).not.toContain("common cold");
		expect(res.affirmedSymptoms).toEqual(["headache"]);
		expect(res.prologAlerts).toEqual(["routine_outpatient"]);
	});

	it("fires stratified Prolog NSAID contraindication alert on Heart Failure Case #2", () => {
		const c2 = CABOT_PRESETS[1];
		const res = runPubSubTriage(c2?.text ?? "");
		expect(res.treatments).toContain("ibuprofen");
		expect(res.prologAlerts).toContain("nsaid_contraindication");
	});

	it("respects negation-as-failure exception for aspirin in Prolog rule", () => {
		const alerts = evaluatePrologAlerts(
			["shortness of breath", "swelling"],
			["ibuprofen", "aspirin"],
		);
		expect(alerts).not.toContain("nsaid_contraindication");
	});

	it("fires urosepsis red flag on Case #4", () => {
		const c4 = CABOT_PRESETS[3];
		const res = runPubSubTriage(c4?.text ?? "");
		expect(res.prologAlerts).toContain("urosepsis_red_flag");
	});

	it("blocks destructive DDL and multi-statement SQL injection", () => {
		expect(validateReadonlySQL("DROP TABLE disease").ok).toBe(false);
		expect(validateReadonlySQL("SELECT * FROM disease; DELETE FROM symptom").ok).toBe(false);
		expect(validateReadonlySQL("SELECT name FROM disease LIMIT 5").ok).toBe(true);
	});

	it("simulates 2-attempt DuckDB self-repair and injection blocking traces", () => {
		const cold = simulateTextToSQLRepair("cold");
		expect(cold.some((s) => s.status === "fail" && s.attempt === 1)).toBe(true);
		expect(cold.some((s) => s.status === "pass" && s.attempt === 2)).toBe(true);
		const inj = simulateTextToSQLRepair("injection");
		expect(inj[inj.length - 1]?.status).toBe("fail");
	});
});
