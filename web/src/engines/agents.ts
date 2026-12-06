import { hybridRRFSearch } from "./vectordb.ts";

export interface ExtractedSpan {
	text: string;
	canonical: string;
	category: "problem" | "treatment" | "polysemy_filtered";
	negated: boolean;
	start: number;
	end: number;
}

export interface CabotCasePreset {
	id: string;
	title: string;
	text: string;
}

export interface NeuroSymbolicTrace {
	spans: ExtractedSpan[];
	affirmedSymptoms: string[];
	negatedTerms: string[];
	treatments: string[];
	prologAlerts: string[];
	busEvents: string[];
	topDifferential: { disease: string; rrfScore: number; cosineSim: number }[];
}

export interface TextToSQLStep {
	attempt: number;
	agent: string;
	status: "info" | "fail" | "pass";
	detail: string;
}

const SYMPTOM_MAP: Record<string, string> = {
	"abdominal pain": "abdominal pain",
	"chest pain": "chest pain",
	"chest pressure": "chest pressure",
	"shortness of breath": "shortness of breath",
	"vomiting blood": "vomiting blood",
	"pain during urination": "pain during urination",
	"blood in urine": "blood in urine",
	"flank pain": "flank pain",
	"sore throat": "sore throat",
	nausea: "nausea",
	fever: "fever",
	chills: "chills",
	coughing: "coughing",
	cough: "coughing",
	fatigue: "fatigue",
	confusion: "confusion",
	swelling: "swelling",
	headache: "headache",
	jaundice: "jaundice",
	sweating: "sweating",
	sugar: "glycosuria",
	albumen: "albuminuria",
	cold: "common cold",
};

const DRUGS = ["ibuprofen", "aspirin", "acetaminophen", "warfarin"];
const NEG_RE = /\b(no|denies|denied|without|negative for|not|never)\b/i;
const ENV_COLD_RE = /\b(room|ward|weather|thermostat|blanket|overnight)\b/i;

export function analyzeClinicalText(text: string): ExtractedSpan[] {
	const lower = text.toLowerCase();
	const spans: ExtractedSpan[] = [];
	const occupied: [number, number][] = [];
	const overlaps = (s: number, e: number) => occupied.some(([os, oe]) => !(e <= os || s >= oe));

	const isNegated = (start: number): boolean => {
		let prefix = lower.slice(Math.max(0, start - 44), start);
		const lastDot = prefix.lastIndexOf(".");
		if (lastDot >= 0) prefix = prefix.slice(lastDot + 1);
		const lastSemi = prefix.lastIndexOf(";");
		if (lastSemi >= 0) prefix = prefix.slice(lastSemi + 1);
		return NEG_RE.test(prefix);
	};

	for (const surf of Object.keys(SYMPTOM_MAP).sort((a, b) => b.length - a.length)) {
		const re = new RegExp(`\\b${surf.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "gi");
		for (const m of lower.matchAll(re)) {
			const s = m.index ?? 0;
			const e = s + surf.length;
			if (overlaps(s, e)) continue;
			if (surf === "cold") {
				const ctx = lower.slice(Math.max(0, s - 32), Math.min(lower.length, e + 32));
				if (ENV_COLD_RE.test(ctx)) {
					spans.push({
						text: text.slice(s, e),
						canonical: "common cold",
						category: "polysemy_filtered",
						negated: false,
						start: s,
						end: e,
					});
					occupied.push([s, e]);
					continue;
				}
			}
			spans.push({
				text: text.slice(s, e),
				canonical: SYMPTOM_MAP[surf] ?? surf,
				category: "problem",
				negated: isNegated(s),
				start: s,
				end: e,
			});
			occupied.push([s, e]);
		}
	}

	for (const drug of DRUGS) {
		const re = new RegExp(`\\b${drug}\\b`, "gi");
		for (const m of lower.matchAll(re)) {
			const s = m.index ?? 0;
			const e = s + drug.length;
			if (overlaps(s, e)) continue;
			spans.push({
				text: text.slice(s, e),
				canonical: drug,
				category: "treatment",
				negated: isNegated(s),
				start: s,
				end: e,
			});
			occupied.push([s, e]);
		}
	}

	return spans.sort((a, b) => a.start - b.start);
}

export function evaluatePrologAlerts(affirmed: string[], treatments: string[]): string[] {
	const has = (s: string) => affirmed.includes(s);
	const taking = (d: string) => treatments.includes(d);
	const alerts: string[] = [];

	if (has("vomiting blood")) alerts.push("gi_bleeding_emergency");
	if (has("chest pain") && has("shortness of breath")) alerts.push("acute_coronary_alert");
	if (has("fever") && has("confusion") && has("pain during urination")) {
		alerts.push("urosepsis_red_flag");
	}
	// Stratified negation-as-failure (\+ taking(aspirin))
	if (
		(taking("ibuprofen") || taking("naproxen")) &&
		has("shortness of breath") &&
		has("swelling") &&
		!taking("aspirin")
	) {
		alerts.push("nsaid_contraindication");
	}
	if (taking("acetaminophen") && has("jaundice")) {
		alerts.push("hepatotoxic_caution");
	}
	if (alerts.length === 0) {
		alerts.push("routine_outpatient");
	}
	return alerts;
}

export function runPubSubTriage(text: string): NeuroSymbolicTrace {
	const spans = analyzeClinicalText(text);
	const affirmedSymptoms = [
		...new Set(spans.filter((s) => s.category === "problem" && !s.negated).map((s) => s.canonical)),
	];
	const negatedTerms = [
		...new Set(
			spans.filter((s) => s.category === "problem" && s.negated).map((s) => s.text.toLowerCase()),
		),
	];
	const treatments = [
		...new Set(
			spans.filter((s) => s.category === "treatment" && !s.negated).map((s) => s.canonical),
		),
	];
	const prologAlerts = evaluatePrologAlerts(affirmedSymptoms, treatments);
	const ranked = hybridRRFSearch(affirmedSymptoms, 0.45).slice(0, 4);

	const busEvents = [
		`[CASE_TEXT] <- CaseSource (${text.length} chars)`,
		`[ENTITIES] <- ClinicalNERAgent (affirmed=${affirmedSymptoms.length}, negated=${negatedTerms.length}, polysemy_dropped=${spans.filter((s) => s.category === "polysemy_filtered").length})`,
		`[SAFETY_ALERTS] <- SymbolicPrologAgent (${prologAlerts.join(", ")})`,
		`[DIFFERENTIAL] <- DuckDBVectorAgent (top="${ranked[0]?.disease ?? "none"}")`,
	];

	return {
		spans,
		affirmedSymptoms,
		negatedTerms,
		treatments,
		prologAlerts,
		busEvents,
		topDifferential: ranked.map((r) => ({
			disease: r.disease,
			rrfScore: r.rrfScore,
			cosineSim: r.cosineSim,
		})),
	};
}

export function validateReadonlySQL(sql: string): { ok: boolean; reason: string } {
	const clean = sql.trim().replace(/;$/, "");
	if (!clean) return { ok: false, reason: "Empty SQL query." };
	if (clean.includes(";")) return { ok: false, reason: "Blocked multi-statement SQL injection." };
	if (!/^(SELECT|WITH|EXPLAIN)\b/i.test(clean)) {
		return { ok: false, reason: "Only read-only SELECT / WITH / EXPLAIN queries are permitted." };
	}
	const bad = clean.match(/\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|COPY|ATTACH)\b/i);
	if (bad)
		return { ok: false, reason: `Blocked forbidden DDL/DML keyword: ${bad[1]?.toUpperCase()}` };
	return { ok: true, reason: "Read-only SQL verified safe." };
}

export function simulateTextToSQLRepair(scenario: "cold" | "taxi" | "injection"): TextToSQLStep[] {
	if (scenario === "injection") {
		const attack = "SELECT * FROM disease; DROP TABLE symptom";
		const check = validateReadonlySQL(attack);
		return [
			{
				attempt: 1,
				agent: "SchemaPruner",
				status: "info",
				detail: "disease(disease_id, name), symptom(symptom_id, name)",
			},
			{ attempt: 1, agent: "SQLGenerator", status: "info", detail: attack },
			{ attempt: 1, agent: "SafetyGuardrail", status: "fail", detail: check.reason },
		];
	}
	if (scenario === "taxi") {
		return [
			{
				attempt: 1,
				agent: "SchemaPruner",
				status: "info",
				detail: "cliente(cli_id, nome, segmento), corrida(corrida_id, cli_id, placa)",
			},
			{
				attempt: 1,
				agent: "SQLGenerator",
				status: "info",
				detail:
					"SELECT cli_id, nome FROM cliente c WHERE NOT EXISTS (SELECT 1 FROM corridas r WHERE r.cli_id = c.cli_id)",
			},
			{
				attempt: 1,
				agent: "DuckDBExecutor",
				status: "fail",
				detail: 'Catalog Error: Table "corridas" does not exist! Did you mean "corrida"?',
			},
			{
				attempt: 2,
				agent: "SQLGenerator",
				status: "info",
				detail:
					"SELECT cli_id, nome FROM cliente c WHERE NOT EXISTS (SELECT 1 FROM corrida r WHERE r.cli_id = c.cli_id)",
			},
			{
				attempt: 2,
				agent: "DuckDBExecutor",
				status: "pass",
				detail: "Executed cleanly: 1 row -> [(1888, 'Melissa')]",
			},
			{
				attempt: 2,
				agent: "SemanticVerifier",
				status: "pass",
				detail: "YES — returns inactive clients using NULL-safe NOT EXISTS.",
			},
		];
	}
	return [
		{
			attempt: 1,
			agent: "SchemaPruner",
			status: "info",
			detail:
				"disease(disease_id, name), symptom(symptom_id, name), disease_symptom(disease_id, symptom_id, incidence)",
		},
		{
			attempt: 1,
			agent: "SQLGenerator",
			status: "info",
			detail:
				"SELECT s.symptom_name, ds.incidence FROM symptom s JOIN disease_symptom ds USING (symptom_id) JOIN disease d USING (disease_id) WHERE d.name = 'common cold' LIMIT 5",
		},
		{
			attempt: 1,
			agent: "DuckDBExecutor",
			status: "fail",
			detail:
				'Binder Error: Referenced column "symptom_name" not found in table "s"! Candidate: "s.name"',
		},
		{
			attempt: 2,
			agent: "SQLGenerator",
			status: "info",
			detail:
				"SELECT s.name AS symptom, ROUND(ds.incidence, 3) AS incidence FROM symptom s JOIN disease_symptom ds USING (symptom_id) JOIN disease d USING (disease_id) WHERE d.name = 'common cold' ORDER BY ds.incidence DESC LIMIT 5",
		},
		{
			attempt: 2,
			agent: "DuckDBExecutor",
			status: "pass",
			detail:
				"Executed cleanly: 5 rows -> [('coughing', 0.503), ('fever', 0.187), ('sore throat', 0.165), ...]",
		},
		{
			attempt: 2,
			agent: "SemanticVerifier",
			status: "pass",
			detail: "YES — top-5 symptoms of common cold ranked by incidence.",
		},
	];
}

export const CABOT_PRESETS: CabotCasePreset[] = [
	{
		id: "cabot-01",
		title: "Cabot 1906 Case #1 — Epigastric Pain & Hematemesis",
		text: "A 47-year-old liquor dealer presents with severe abdominal pain, nausea, and vomiting blood. Exam shows no fever, no chest pain, and no cough. Urine shows no sugar and no albumen.",
	},
	{
		id: "cabot-02",
		title: "Case #2 — Heart Failure + Ibuprofen Contraindication",
		text: "A 64-year-old patient reports progressive shortness of breath, leg swelling, persistent fatigue, and coughing. Denies fever and denies chills. Currently taking ibuprofen for knee pain.",
	},
	{
		id: "cabot-03",
		title: "Case #3 — Environmental Polysemy Trap (Cold Room)",
		text: "The hospital ward room was cold overnight due to a broken thermostat. She has no fever, no sore throat, and denies coughing or shortness of breath. Only complaint is mild headache.",
	},
	{
		id: "cabot-04",
		title: "Case #4 — Acute Urosepsis Red Flag",
		text: "A 73-year-old woman arrives with high fever, chills, flank pain, pain during urination, blood in urine, nausea, and confusion. Denies chest pain.",
	},
];
