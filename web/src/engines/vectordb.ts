export interface DiseaseProfile {
	id: number;
	name: string;
	system: "Cardiovascular" | "Respiratory" | "Gastrointestinal" | "Urinary" | "Neurologic";
	symptoms: Record<string, number>;
	vec: number[];
	pca2d: [number, number];
}

export interface HybridRankRow {
	disease: string;
	system: string;
	rrfScore: number;
	symbolicRank: number | null;
	vectorRank: number;
	cosineSim: number;
	matchedSymptoms: number;
}

export const ALL_SYMPTOMS = [
	"chest pain",
	"shortness of breath",
	"chest pressure",
	"sweating",
	"wheezing",
	"coughing",
	"fever",
	"chills",
	"sore throat",
	"abdominal pain",
	"nausea",
	"vomiting blood",
	"jaundice",
	"pain during urination",
	"blood in urine",
	"flank pain",
	"confusion",
	"headache",
	"fatigue",
	"swelling",
] as const;

// 8-D clinically calibrated L2-normalized embeddings grounded in Rotmensch et al. (2017) incidence profiles
function norm(v: number[]): number[] {
	const mag = Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1;
	return v.map((x) => x / mag);
}

export const HEALTH_KG_DISEASES: DiseaseProfile[] = [
	{
		id: 1,
		name: "heart attack",
		system: "Cardiovascular",
		symptoms: {
			"chest pain": 0.42,
			"chest pressure": 0.24,
			"shortness of breath": 0.21,
			sweating: 0.14,
			nausea: 0.11,
		},
		vec: norm([0.95, 0.22, 0.05, 0.02, 0.06, 0.72, 0.12, 0.1]),
		pca2d: [0.88, 0.52],
	},
	{
		id: 2,
		name: "angina",
		system: "Cardiovascular",
		symptoms: {
			"chest pain": 0.46,
			"chest pressure": 0.29,
			"shortness of breath": 0.18,
			sweating: 0.09,
			fatigue: 0.07,
		},
		vec: norm([0.92, 0.2, 0.04, 0.01, 0.04, 0.68, 0.08, 0.05]),
		pca2d: [0.84, 0.61],
	},
	{
		id: 3,
		name: "congestive heart failure",
		system: "Cardiovascular",
		symptoms: {
			"shortness of breath": 0.41,
			swelling: 0.28,
			fatigue: 0.19,
			coughing: 0.14,
			"chest pain": 0.12,
		},
		vec: norm([0.74, 0.58, 0.06, 0.04, 0.05, 0.46, 0.35, 0.1]),
		pca2d: [0.62, 0.31],
	},
	{
		id: 4,
		name: "asthma",
		system: "Respiratory",
		symptoms: {
			wheezing: 0.44,
			"shortness of breath": 0.37,
			coughing: 0.31,
			"chest pressure": 0.12,
		},
		vec: norm([0.24, 0.94, 0.05, 0.03, 0.04, 0.18, 0.09, 0.12]),
		pca2d: [0.18, 0.85],
	},
	{
		id: 5,
		name: "pneumonia",
		system: "Respiratory",
		symptoms: {
			coughing: 0.39,
			fever: 0.33,
			"shortness of breath": 0.28,
			chills: 0.18,
			"chest pain": 0.11,
		},
		vec: norm([0.28, 0.88, 0.07, 0.12, 0.09, 0.12, 0.08, 0.62]),
		pca2d: [0.05, 0.64],
	},
	{
		id: 6,
		name: "upper respiratory infection",
		system: "Respiratory",
		symptoms: {
			coughing: 0.5,
			fever: 0.19,
			"sore throat": 0.17,
			"shortness of breath": 0.15,
			chills: 0.12,
			headache: 0.06,
		},
		vec: norm([0.1, 0.82, 0.06, 0.06, 0.18, 0.05, 0.04, 0.54]),
		pca2d: [-0.08, 0.81],
	},
	{
		id: 7,
		name: "cirrhosis of the liver",
		system: "Gastrointestinal",
		symptoms: {
			"abdominal pain": 0.24,
			"vomiting blood": 0.21,
			jaundice: 0.29,
			nausea: 0.16,
			fatigue: 0.18,
			swelling: 0.19,
		},
		vec: norm([0.08, 0.07, 0.92, 0.08, 0.12, 0.1, 0.44, 0.16]),
		pca2d: [-0.68, 0.22],
	},
	{
		id: 8,
		name: "gastritis",
		system: "Gastrointestinal",
		symptoms: {
			"abdominal pain": 0.38,
			nausea: 0.29,
			"vomiting blood": 0.12,
			"chest pain": 0.08,
			fatigue: 0.06,
		},
		vec: norm([0.16, 0.05, 0.91, 0.07, 0.06, 0.22, 0.08, 0.09]),
		pca2d: [-0.74, 0.46],
	},
	{
		id: 9,
		name: "gallstones",
		system: "Gastrointestinal",
		symptoms: { "abdominal pain": 0.41, nausea: 0.25, jaundice: 0.22, fever: 0.14, chills: 0.11 },
		vec: norm([0.07, 0.06, 0.88, 0.12, 0.05, 0.11, 0.12, 0.38]),
		pca2d: [-0.58, 0.05],
	},
	{
		id: 10,
		name: "urinary tract infection",
		system: "Urinary",
		symptoms: {
			"pain during urination": 0.42,
			"blood in urine": 0.31,
			fever: 0.18,
			"flank pain": 0.16,
			chills: 0.12,
			confusion: 0.1,
		},
		vec: norm([0.04, 0.06, 0.12, 0.96, 0.15, 0.04, 0.06, 0.56]),
		pca2d: [-0.15, -0.78],
	},
	{
		id: 11,
		name: "acute renal failure",
		system: "Urinary",
		symptoms: {
			fatigue: 0.22,
			nausea: 0.19,
			confusion: 0.18,
			"blood in urine": 0.15,
			swelling: 0.21,
			"shortness of breath": 0.09,
		},
		vec: norm([0.21, 0.18, 0.26, 0.84, 0.28, 0.08, 0.39, 0.28]),
		pca2d: [-0.32, -0.58],
	},
	{
		id: 12,
		name: "migraine",
		system: "Neurologic",
		symptoms: { headache: 0.58, nausea: 0.24, fatigue: 0.11, confusion: 0.08 },
		vec: norm([0.05, 0.08, 0.22, 0.04, 0.94, 0.08, 0.04, 0.07]),
		pca2d: [0.46, -0.66],
	},
	{
		id: 13,
		name: "sepsis",
		system: "Urinary",
		symptoms: {
			fever: 0.38,
			chills: 0.27,
			confusion: 0.24,
			"shortness of breath": 0.16,
			fatigue: 0.18,
			"flank pain": 0.09,
		},
		vec: norm([0.22, 0.35, 0.16, 0.62, 0.34, 0.1, 0.12, 0.88]),
		pca2d: [0.12, -0.35],
	},
];

export function cosineSimilarity(a: number[], b: number[]): number {
	let dot = 0;
	let na = 0;
	let nb = 0;
	for (let i = 0; i < a.length; i++) {
		const ai = a[i] ?? 0;
		const bi = b[i] ?? 0;
		dot += ai * bi;
		na += ai * ai;
		nb += bi * bi;
	}
	return dot / (Math.sqrt(na * nb) || 1);
}

export function hybridRRFSearch(
	selectedSymptoms: string[],
	alphaVector = 0.5,
	rrfK = 10,
): HybridRankRow[] {
	const syms = selectedSymptoms.map((s) => s.toLowerCase().trim()).filter(Boolean);
	if (syms.length === 0) return [];

	// Compute IDF per symptom across catalog
	const idf = new Map<string, number>();
	for (const sym of syms) {
		const df = HEALTH_KG_DISEASES.filter((d) => (d.symptoms[sym] ?? 0) > 0).length;
		idf.set(sym, Math.log((HEALTH_KG_DISEASES.length + 1) / (df + 1)) + 1);
	}

	// Symbolic incidence-IDF ranking
	const symScores = HEALTH_KG_DISEASES.map((d) => {
		let score = 0;
		let matched = 0;
		for (const sym of syms) {
			const inc = d.symptoms[sym] ?? 0;
			if (inc > 0) {
				matched++;
				score += inc * (idf.get(sym) ?? 1);
			}
		}
		return { id: d.id, score, matched };
	}).sort((a, b) => b.matched - a.matched || b.score - a.score);

	const symRank = new Map<number, { rank: number | null; matched: number }>();
	symScores.forEach((s, idx) => {
		symRank.set(s.id, { rank: s.matched > 0 ? idx + 1 : null, matched: s.matched });
	});

	// Build symptom query centroid from diseases containing selected symptoms
	const dim = HEALTH_KG_DISEASES[0]?.vec.length ?? 8;
	const qVec = new Array<number>(dim).fill(0);
	let totalW = 0;
	for (const sym of syms) {
		for (const d of HEALTH_KG_DISEASES) {
			const inc = d.symptoms[sym] ?? 0;
			if (inc > 0) {
				const w = inc * (idf.get(sym) ?? 1);
				for (let i = 0; i < dim; i++) qVec[i] = (qVec[i] ?? 0) + w * (d.vec[i] ?? 0);
				totalW += w;
			}
		}
	}
	const qNorm = totalW > 0 ? norm(qVec) : qVec;

	const vecScores = HEALTH_KG_DISEASES.map((d) => ({
		disease: d,
		cos: cosineSimilarity(d.vec, qNorm),
	})).sort((a, b) => b.cos - a.cos);

	const fallbackRank = HEALTH_KG_DISEASES.length + 2;
	return vecScores
		.map((item, vIdx) => {
			const vRank = vIdx + 1;
			const sInfo = symRank.get(item.disease.id) ?? { rank: null, matched: 0 };
			const effSRank = sInfo.rank ?? fallbackRank;
			const rrf = (1 - alphaVector) / (rrfK + effSRank) + alphaVector / (rrfK + vRank);
			return {
				disease: item.disease.name,
				system: item.disease.system,
				rrfScore: Number(rrf.toFixed(5)),
				symbolicRank: sInfo.rank,
				vectorRank: vRank,
				cosineSim: Number(item.cos.toFixed(3)),
				matchedSymptoms: sInfo.matched,
			};
		})
		.sort((a, b) => b.rrfScore - a.rrfScore || b.cosineSim - a.cosineSim);
}
