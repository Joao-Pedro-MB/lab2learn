export interface GraphNode {
	id: string;
	label: string;
	group: string;
	x: number;
	y: number;
}

export interface GraphEdge {
	source: string;
	target: string;
	weight: number;
	rel?: string;
}

export interface NetworkPreset {
	id: string;
	title: string;
	description: string;
	directed: boolean;
	nodes: GraphNode[];
	edges: GraphEdge[];
}

export interface NetworkAnalysis {
	pagerank: Record<string, number>;
	betweenness: Record<string, number>;
	degree: Record<string, number>;
	communities: Record<string, number>;
	modularityQ: number;
}

export function computePageRank(
	nodes: GraphNode[],
	edges: GraphEdge[],
	directed: boolean,
	alpha = 0.85,
	maxIter = 120,
): Record<string, number> {
	const n = nodes.length;
	if (n === 0) return {};
	const adj = new Map<string, { dst: string; w: number }[]>();
	for (const nd of nodes) adj.set(nd.id, []);
	for (const e of edges) {
		adj.get(e.source)?.push({ dst: e.target, w: e.weight });
		if (!directed) adj.get(e.target)?.push({ dst: e.source, w: e.weight });
	}
	const outSum = new Map<string, number>();
	for (const [u, list] of adj.entries()) {
		outSum.set(
			u,
			list.reduce((acc, x) => acc + x.w, 0),
		);
	}
	let r = new Map<string, number>(nodes.map((nd) => [nd.id, 1 / n]));
	for (let iter = 0; iter < maxIter; iter++) {
		let dangling = 0;
		for (const nd of nodes) {
			if ((outSum.get(nd.id) ?? 0) === 0) dangling += r.get(nd.id) ?? 0;
		}
		const next = new Map<string, number>();
		const base = (1 - alpha + alpha * dangling) / n;
		for (const nd of nodes) next.set(nd.id, base);
		for (const [u, list] of adj.entries()) {
			const tot = outSum.get(u) ?? 0;
			if (tot <= 0) continue;
			const ru = r.get(u) ?? 0;
			for (const { dst, w } of list) {
				next.set(dst, (next.get(dst) ?? 0) + alpha * ru * (w / tot));
			}
		}
		let diff = 0;
		for (const nd of nodes) diff += Math.abs((next.get(nd.id) ?? 0) - (r.get(nd.id) ?? 0));
		r = next;
		if (diff < 1e-10) break;
	}
	const sum = [...r.values()].reduce((a, b) => a + b, 0) || 1;
	const out: Record<string, number> = {};
	for (const [k, v] of r.entries()) out[k] = v / sum;
	return out;
}

export function computeBetweenness(nodes: GraphNode[], edges: GraphEdge[]): Record<string, number> {
	const adj = new Map<string, string[]>();
	for (const n of nodes) adj.set(n.id, []);
	for (const e of edges) {
		adj.get(e.source)?.push(e.target);
		adj.get(e.target)?.push(e.source);
	}
	const cb: Record<string, number> = {};
	for (const n of nodes) cb[n.id] = 0;

	for (const s of nodes) {
		const stack: string[] = [];
		const pred = new Map<string, string[]>();
		const sigma = new Map<string, number>();
		const dist = new Map<string, number>();
		for (const v of nodes) {
			pred.set(v.id, []);
			sigma.set(v.id, 0);
			dist.set(v.id, -1);
		}
		sigma.set(s.id, 1);
		dist.set(s.id, 0);
		const queue: string[] = [s.id];
		while (queue.length > 0) {
			const v = queue.shift() ?? "";
			stack.push(v);
			const dv = dist.get(v) ?? 0;
			for (const w of adj.get(v) ?? []) {
				if ((dist.get(w) ?? -1) < 0) {
					queue.push(w);
					dist.set(w, dv + 1);
				}
				if (dist.get(w) === dv + 1) {
					sigma.set(w, (sigma.get(w) ?? 0) + (sigma.get(v) ?? 0));
					pred.get(w)?.push(v);
				}
			}
		}
		const delta = new Map<string, number>(nodes.map((v) => [v.id, 0]));
		while (stack.length > 0) {
			const w = stack.pop() ?? "";
			const sw = sigma.get(w) ?? 1;
			const dw = delta.get(w) ?? 0;
			for (const v of pred.get(w) ?? []) {
				const contrib = ((sigma.get(v) ?? 0) / sw) * (1 + dw);
				delta.set(v, (delta.get(v) ?? 0) + contrib);
			}
			if (w !== s.id) cb[w] = (cb[w] ?? 0) + dw;
		}
	}
	const scale = nodes.length > 2 ? (nodes.length - 1) * (nodes.length - 2) : 1;
	for (const k of Object.keys(cb)) cb[k] = (cb[k] ?? 0) / scale;
	return cb;
}

export function detectGreedyCommunities(
	nodes: GraphNode[],
	edges: GraphEdge[],
): { communities: Record<string, number>; modularityQ: number } {
	const adj = new Map<string, { dst: string; w: number }[]>();
	for (const n of nodes) adj.set(n.id, []);
	let m2 = 0;
	for (const e of edges) {
		adj.get(e.source)?.push({ dst: e.target, w: e.weight });
		adj.get(e.target)?.push({ dst: e.source, w: e.weight });
		m2 += 2 * e.weight;
	}
	const kDeg = new Map<string, number>();
	for (const n of nodes) {
		kDeg.set(
			n.id,
			(adj.get(n.id) ?? []).reduce((a, b) => a + b.w, 0),
		);
	}
	const comm = new Map<string, number>(nodes.map((n, i) => [n.id, i]));
	for (let pass = 0; pass < 12; pass++) {
		let moved = false;
		for (const n of nodes) {
			const u = n.id;
			const curC = comm.get(u) ?? 0;
			const ki = kDeg.get(u) ?? 0;
			const neighborComms = new Map<number, number>();
			for (const { dst, w } of adj.get(u) ?? []) {
				const c = comm.get(dst) ?? 0;
				neighborComms.set(c, (neighborComms.get(c) ?? 0) + w);
			}
			let bestC = curC;
			let bestGain = 0;
			for (const [candC, kIn] of neighborComms.entries()) {
				if (candC === curC) continue;
				let sumTotCand = 0;
				let sumTotCur = 0;
				for (const other of nodes) {
					if (other.id === u) continue;
					const oc = comm.get(other.id) ?? 0;
					if (oc === candC) sumTotCand += kDeg.get(other.id) ?? 0;
					if (oc === curC) sumTotCur += kDeg.get(other.id) ?? 0;
				}
				const kCurIn = neighborComms.get(curC) ?? 0;
				const gain =
					(2 * (kIn - kCurIn)) / (m2 || 1) -
					(2 * ki * (sumTotCand - sumTotCur)) / ((m2 || 1) * (m2 || 1));
				if (gain > bestGain + 1e-9) {
					bestGain = gain;
					bestC = candC;
				}
			}
			if (bestC !== curC) {
				comm.set(u, bestC);
				moved = true;
			}
		}
		if (!moved) break;
	}

	// Re-index communities 0..K-1 and compute exact Modularity Q
	const remap = new Map<number, number>();
	const out: Record<string, number> = {};
	for (const n of nodes) {
		const raw = comm.get(n.id) ?? 0;
		if (!remap.has(raw)) remap.set(raw, remap.size);
		out[n.id] = remap.get(raw) ?? 0;
	}
	let q = 0;
	if (m2 > 0) {
		const edgeW = new Map<string, number>();
		for (const e of edges) {
			edgeW.set(`${e.source}|${e.target}`, (edgeW.get(`${e.source}|${e.target}`) ?? 0) + e.weight);
			edgeW.set(`${e.target}|${e.source}`, (edgeW.get(`${e.target}|${e.source}`) ?? 0) + e.weight);
		}
		for (const u of nodes) {
			for (const v of nodes) {
				if (out[u.id] === out[v.id]) {
					const aij = edgeW.get(`${u.id}|${v.id}`) ?? 0;
					q += aij - ((kDeg.get(u.id) ?? 0) * (kDeg.get(v.id) ?? 0)) / m2;
				}
			}
		}
		q /= m2;
	}
	return { communities: out, modularityQ: q };
}

export function shortestPathBFS(
	nodes: GraphNode[],
	edges: GraphEdge[],
	startId: string,
	endId: string,
): string[] {
	if (startId === endId) return [startId];
	const adj = new Map<string, string[]>();
	for (const n of nodes) adj.set(n.id, []);
	for (const e of edges) {
		adj.get(e.source)?.push(e.target);
		adj.get(e.target)?.push(e.source);
	}
	const visited = new Set<string>([startId]);
	const parent = new Map<string, string>();
	const queue = [startId];
	while (queue.length > 0) {
		const u = queue.shift() ?? "";
		for (const v of adj.get(u) ?? []) {
			if (!visited.has(v)) {
				visited.add(v);
				parent.set(v, u);
				if (v === endId) {
					const path = [endId];
					let cur = endId;
					while (parent.has(cur)) {
						cur = parent.get(cur) ?? "";
						path.unshift(cur);
					}
					return path;
				}
				queue.push(v);
			}
		}
	}
	return [];
}

export function analyzeNetwork(preset: NetworkPreset, alpha: number): NetworkAnalysis {
	const pagerank = computePageRank(preset.nodes, preset.edges, preset.directed, alpha);
	const betweenness = computeBetweenness(preset.nodes, preset.edges);
	const degree: Record<string, number> = {};
	for (const n of preset.nodes) degree[n.id] = 0;
	for (const e of preset.edges) {
		degree[e.source] = (degree[e.source] ?? 0) + 1;
		degree[e.target] = (degree[e.target] ?? 0) + 1;
	}
	const { communities, modularityQ } = detectGreedyCommunities(preset.nodes, preset.edges);
	return { pagerank, betweenness, degree, communities, modularityQ };
}

export function projectBipartiteWeights(
	mode: "raw" | "newman" | "cosine",
): { pair: string; weight: number }[] {
	// Representative NHANES Hematology Fishbone anomaly bipartite incidence
	const patientAnomalies: string[][] = [
		["Hgb", "HCT"],
		["Hgb", "HCT"],
		["Hgb", "HCT", "Iron"],
		["Hgb", "HCT", "RDW", "MCV"],
		["WBC", "PLT"],
		["WBC", "Hgb", "HCT", "PLT", "RDW"],
		["WBC", "Iron"],
		["Hgb", "HCT", "MCV"],
		["Iron", "RDW", "Hgb"],
	];
	const deg = new Map<string, Set<number>>();
	const raw = new Map<string, number>();
	const newman = new Map<string, number>();
	patientAnomalies.forEach((markers, pid) => {
		for (const m of markers) {
			if (!deg.has(m)) deg.set(m, new Set());
			deg.get(m)?.add(pid);
		}
		const sorted = [...markers].sort();
		for (let i = 0; i < sorted.length; i++) {
			for (let j = i + 1; j < sorted.length; j++) {
				const key = `${sorted[i]} ↔ ${sorted[j]}`;
				raw.set(key, (raw.get(key) ?? 0) + 1);
				newman.set(key, (newman.get(key) ?? 0) + 1 / Math.max(sorted.length - 1, 1));
			}
		}
	});
	const res: { pair: string; weight: number }[] = [];
	for (const [pair, rVal] of raw.entries()) {
		const [a, b] = pair.split(" ↔ ");
		let w = rVal;
		if (mode === "newman") {
			w = newman.get(pair) ?? 0;
		} else if (mode === "cosine") {
			const da = deg.get(a ?? "")?.size ?? 1;
			const db = deg.get(b ?? "")?.size ?? 1;
			w = rVal / Math.sqrt(da * db);
		}
		res.push({ pair, weight: Number(w.toFixed(3)) });
	}
	return res.sort((a, b) => b.weight - a.weight);
}

export const NETWORK_PRESETS: Record<string, NetworkPreset> = {
	pharma: {
		id: "pharma",
		title: "Pharmacovigilance Property Graph",
		description:
			"Drug–Pathology–SideEffect graph with :TREATS, :CAUSES, and :SAME_AS relationships.",
		directed: false,
		nodes: [
			{ id: "Aspirin", label: "Aspirin", group: "Drug", x: 130, y: 90 },
			{ id: "Ibuprofen", label: "Ibuprofen", group: "Drug", x: 130, y: 200 },
			{ id: "Acetaminophen", label: "Acetaminophen", group: "Drug", x: 130, y: 310 },
			{ id: "Dipyrone", label: "Dipyrone", group: "Drug", x: 250, y: 340 },
			{ id: "Fever", label: "Fever", group: "Pathology", x: 350, y: 145 },
			{ id: "Pain", label: "Acute Pain", group: "Pathology", x: 350, y: 265 },
			{ id: "Inflammation", label: "Inflammation", group: "Pathology", x: 350, y: 55 },
			{ id: "GIBleed", label: "GI Bleeding", group: "SideEffect", x: 540, y: 105 },
			{ id: "Hepato", label: "Hepatotoxicity", group: "SideEffect", x: 540, y: 280 },
		],
		edges: [
			{ source: "Aspirin", target: "Fever", weight: 1, rel: "TREATS" },
			{ source: "Aspirin", target: "Inflammation", weight: 1, rel: "TREATS" },
			{ source: "Ibuprofen", target: "Fever", weight: 1, rel: "TREATS" },
			{ source: "Ibuprofen", target: "Pain", weight: 1, rel: "TREATS" },
			{ source: "Ibuprofen", target: "Inflammation", weight: 1, rel: "TREATS" },
			{ source: "Acetaminophen", target: "Fever", weight: 1, rel: "TREATS" },
			{ source: "Acetaminophen", target: "Pain", weight: 1, rel: "TREATS" },
			{ source: "Dipyrone", target: "Fever", weight: 1, rel: "TREATS" },
			{ source: "Dipyrone", target: "Pain", weight: 1, rel: "TREATS" },
			{ source: "Aspirin", target: "GIBleed", weight: 1, rel: "CAUSES" },
			{ source: "Ibuprofen", target: "GIBleed", weight: 1, rel: "CAUSES" },
			{ source: "Acetaminophen", target: "Hepato", weight: 1, rel: "CAUSES" },
		],
	},
	karate: {
		id: "karate",
		title: "Zachary's Karate Club (Faction Split)",
		description:
			"Classic 16-node core subgraph illustrating leader hubs (Mr. Hi vs. Officer) and bridge members.",
		directed: false,
		nodes: [
			{ id: "MrHi", label: "Mr. Hi (1)", group: "ClubA", x: 110, y: 190 },
			{ id: "M2", label: "M2", group: "ClubA", x: 190, y: 90 },
			{ id: "M3", label: "M3 (Bridge)", group: "Bridge", x: 315, y: 155 },
			{ id: "M4", label: "M4", group: "ClubA", x: 190, y: 280 },
			{ id: "M5", label: "M5", group: "ClubA", x: 75, y: 95 },
			{ id: "M6", label: "M6", group: "ClubA", x: 75, y: 290 },
			{ id: "M9", label: "M9 (Bridge)", group: "Bridge", x: 315, y: 255 },
			{ id: "M14", label: "M14", group: "ClubA", x: 245, y: 190 },
			{ id: "M32", label: "M32", group: "ClubB", x: 430, y: 110 },
			{ id: "M33", label: "M33", group: "ClubB", x: 445, y: 265 },
			{ id: "Officer", label: "Officer (34)", group: "ClubB", x: 545, y: 190 },
			{ id: "M24", label: "M24", group: "ClubB", x: 525, y: 85 },
			{ id: "M30", label: "M30", group: "ClubB", x: 525, y: 300 },
		],
		edges: [
			{ source: "MrHi", target: "M2", weight: 1 },
			{ source: "MrHi", target: "M3", weight: 1 },
			{ source: "MrHi", target: "M4", weight: 1 },
			{ source: "MrHi", target: "M5", weight: 1 },
			{ source: "MrHi", target: "M6", weight: 1 },
			{ source: "MrHi", target: "M14", weight: 1 },
			{ source: "M2", target: "M3", weight: 1 },
			{ source: "M2", target: "M4", weight: 1 },
			{ source: "M4", target: "M14", weight: 1 },
			{ source: "M5", target: "M6", weight: 1 },
			{ source: "M3", target: "M9", weight: 1 },
			{ source: "M3", target: "M33", weight: 1 },
			{ source: "M9", target: "M33", weight: 1 },
			{ source: "M9", target: "Officer", weight: 1 },
			{ source: "M14", target: "Officer", weight: 1 },
			{ source: "M32", target: "Officer", weight: 1 },
			{ source: "M32", target: "M33", weight: 1 },
			{ source: "M32", target: "M24", weight: 1 },
			{ source: "M33", target: "Officer", weight: 1 },
			{ source: "M33", target: "M30", weight: 1 },
			{ source: "M24", target: "Officer", weight: 1 },
			{ source: "M30", target: "Officer", weight: 1 },
		],
	},
	symptoms: {
		id: "symptoms",
		title: "Human Symptoms–Disease Subgraph (Zhou et al., 2014)",
		description:
			"Neurologic, Cardiovascular, and Respiratory disease modules bridged by systemic syndromes.",
		directed: false,
		nodes: [
			{ id: "Alzheimer", label: "Alzheimer", group: "Neuro", x: 110, y: 95 },
			{ id: "Dementia", label: "Vasc. Dementia", group: "Neuro", x: 215, y: 65 },
			{ id: "Memory", label: "Memory Dis.", group: "Neuro", x: 130, y: 200 },
			{ id: "Stroke", label: "Stroke", group: "Bridge", x: 315, y: 145 },
			{ id: "MI", label: "Heart Attack", group: "Cardio", x: 465, y: 95 },
			{ id: "Angina", label: "Angina", group: "Cardio", x: 550, y: 175 },
			{ id: "CHF", label: "Heart Failure", group: "Bridge", x: 425, y: 220 },
			{ id: "COPD", label: "COPD", group: "Resp", x: 315, y: 315 },
			{ id: "Asthma", label: "Asthma", group: "Resp", x: 465, y: 325 },
			{ id: "Pneumonia", label: "Pneumonia", group: "Resp", x: 185, y: 315 },
		],
		edges: [
			{ source: "Alzheimer", target: "Dementia", weight: 0.91 },
			{ source: "Alzheimer", target: "Memory", weight: 0.84 },
			{ source: "Dementia", target: "Memory", weight: 0.88 },
			{ source: "Dementia", target: "Stroke", weight: 0.62 },
			{ source: "Stroke", target: "MI", weight: 0.54 },
			{ source: "MI", target: "Angina", weight: 0.89 },
			{ source: "MI", target: "CHF", weight: 0.78 },
			{ source: "Angina", target: "CHF", weight: 0.72 },
			{ source: "CHF", target: "COPD", weight: 0.64 },
			{ source: "CHF", target: "Pneumonia", weight: 0.51 },
			{ source: "COPD", target: "Asthma", weight: 0.86 },
			{ source: "COPD", target: "Pneumonia", weight: 0.71 },
			{ source: "Asthma", target: "Pneumonia", weight: 0.58 },
		],
	},
};
