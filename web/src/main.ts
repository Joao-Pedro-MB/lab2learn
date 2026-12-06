import "./styles.css";
import { CABOT_PRESETS, runPubSubTriage, simulateTextToSQLRepair } from "./engines/agents.ts";
import {
	evaluateRA,
	type PlanTrace,
	RA_CHALLENGES,
	RA_PRESETS,
	relationsEqual,
} from "./engines/algebra.ts";
import {
	analyzeNetwork,
	NETWORK_PRESETS,
	projectBipartiteWeights,
	shortestPathBFS,
} from "./engines/graphs.ts";
import { ALL_SYMPTOMS, HEALTH_KG_DISEASES, hybridRRFSearch } from "./engines/vectordb.ts";

type TabId = "algebra" | "graphs" | "vectordb" | "agents";

const COMM_COLORS = ["#3b82f6", "#f43f5e", "#14b8a6", "#f59e0b", "#8b5cf6"];

function escapeHtml(s: string): string {
	return s
		.replace(/&/g, "&amp;")
		.replace(/</g, "&lt;")
		.replace(/>/g, "&gt;")
		.replace(/"/g, "&quot;");
}

function renderPlanTreeSVG(trace: PlanTrace): string {
	const nodes: { label: string; sub: string; x: number; y: number; parent?: [number, number] }[] =
		[];
	const dx = 148;
	const dy = 66;
	let leafCounter = 0;

	function layout(node: PlanTrace, depth: number): [number, number] {
		if (node.children.length === 0) {
			const x = 80 + leafCounter * dx;
			leafCounter++;
			const y = 38 + depth * dy;
			nodes.push({ label: `${node.operator} (${node.rowCount})`, sub: node.detail, x, y });
			return [x, y];
		}
		const childPos = node.children.map((c) => layout(c, depth + 1));
		const x = childPos.reduce((s, p) => s + p[0], 0) / childPos.length;
		const y = 38 + depth * dy;
		nodes.push({ label: `${node.operator} (${node.rowCount})`, sub: node.detail, x, y });
		for (const cp of childPos) {
			const childNode = nodes.find((n) => n.x === cp[0] && n.y === cp[1]);
			if (childNode) childNode.parent = [x, y];
		}
		return [x, y];
	}

	layout(trace, 0);
	const width = Math.max(460, leafCounter * dx + 80);
	const height = Math.max(180, Math.max(...nodes.map((n) => n.y)) + 52);

	const edgesSvg = nodes
		.filter((n) => n.parent)
		.map(
			(n) =>
				`<line x1="${n.parent?.[0]}" y1="${(n.parent?.[1] ?? 0) + 18}" x2="${n.x}" y2="${n.y - 18}" stroke="#64748b" stroke-width="1.6"/>`,
		)
		.join("");

	const nodesSvg = nodes
		.map(
			(n) => `
			<g transform="translate(${n.x},${n.y})">
				<rect x="-66" y="-20" width="132" height="40" rx="8" fill="#1e293b" stroke="#3b82f6" stroke-width="1.4"/>
				<text y="-3" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="700">${escapeHtml(n.label)}</text>
				<text y="12" text-anchor="middle" fill="#94a3b8" font-size="9">${escapeHtml(n.sub.slice(0, 22))}</text>
			</g>`,
		)
		.join("");

	return `<svg class="viz" viewBox="0 0 ${width} ${height}">${edgesSvg}${nodesSvg}</svg>`;
}

function mountApp(): void {
	const root = document.getElementById("app");
	if (!root) return;

	let activeTab: TabId = (window.location.hash.replace("#", "") as TabId) || "algebra";
	if (!["algebra", "graphs", "vectordb", "agents"].includes(activeTab)) activeTab = "algebra";

	// State per tab
	let raPreset = "taxi";
	let raExpr = RA_CHALLENGES[0]?.starterExpr ?? "";
	let raChallengeId = RA_CHALLENGES[0]?.id ?? "ch1";

	let graphPresetId = "pharma";
	let graphAlpha = 0.85;
	let graphSizeBy: "pagerank" | "betweenness" | "degree" = "pagerank";
	let graphBipMode: "raw" | "newman" | "cosine" = "cosine";
	let graphStart = "Ibuprofen";
	let graphEnd = "Hepato";

	const selectedSymptoms = new Set<string>(["chest pain", "shortness of breath", "chest pressure"]);
	let vecAlpha = 0.45;

	let cabotIdx = 0;
	let cabotCustomText = CABOT_PRESETS[0]?.text ?? "";
	let sqlScenario: "cold" | "taxi" | "injection" = "cold";

	function render(): void {
		if (!root) return;
		root.innerHTML = `
			<header class="topbar">
				<div class="brand">
					<span>lab2learn</span>
					<span class="badge">v2.0 Interactive Workbench</span>
				</div>
				<nav class="tabs">
					<button class="tab-btn ${activeTab === "algebra" ? "active" : ""}" data-tab="algebra">1. Relational Algebra &amp; SQL</button>
					<button class="tab-btn ${activeTab === "graphs" ? "active" : ""}" data-tab="graphs">2. Graphs &amp; Network Science</button>
					<button class="tab-btn ${activeTab === "vectordb" ? "active" : ""}" data-tab="vectordb">3. DuckDB Vector Hybrid RRF</button>
					<button class="tab-btn ${activeTab === "agents" ? "active" : ""}" data-tab="agents">4. Neuro-Symbolic Agents</button>
				</nav>
				<button class="btn sm" id="theme-toggle">Toggle Light/Dark</button>
			</header>
			<main class="workspace" id="tab-body"></main>
		`;

		root.querySelectorAll<HTMLButtonElement>("[data-tab]").forEach((btn) => {
			btn.addEventListener("click", () => {
				const t = btn.dataset.tab as TabId;
				activeTab = t;
				window.location.hash = t;
				render();
			});
		});

		root.querySelector("#theme-toggle")?.addEventListener("click", () => {
			const html = document.documentElement;
			html.dataset.theme = html.dataset.theme === "light" ? "dark" : "light";
		});

		const body = root.querySelector<HTMLElement>("#tab-body");
		if (!body) return;
		if (activeTab === "algebra") renderAlgebraTab(body);
		else if (activeTab === "graphs") renderGraphsTab(body);
		else if (activeTab === "vectordb") renderVectorTab(body);
		else renderAgentsTab(body);
	}

	function renderAlgebraTab(container: HTMLElement): void {
		const env = RA_PRESETS[raPreset] ?? RA_PRESETS.taxi;
		if (!env) return;
		const challenge = RA_CHALLENGES.find((c) => c.id === raChallengeId);
		let evalOutHtml = "";
		let sqlOut = "";
		let treeSvg = "";
		let verdictHtml = "";

		try {
			const res = evaluateRA(raExpr, env);
			sqlOut = res.sql;
			treeSvg = renderPlanTreeSVG(res.trace);
			const head = res.relation.columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
			const rowsHtml = res.relation.rows
				.map(
					(r) =>
						`<tr>${r.map((v) => `<td>${escapeHtml(v === null ? "NULL" : String(v))}</td>`).join("")}</tr>`,
				)
				.join("");
			evalOutHtml = `<p class="muted">${res.relation.rows.length} tuples returned</p>
				<table class="rel-table"><thead><tr>${head}</tr></thead><tbody>${rowsHtml}</tbody></table>`;

			if (challenge && challenge.preset === raPreset) {
				const ref = evaluateRA(challenge.referenceExpr, env);
				const ok = relationsEqual(res.relation, ref.relation);
				verdictHtml = ok
					? `<span class="status-pill pass">CHALLENGE PASSED — Exact set match!</span>`
					: `<span class="status-pill fail">Mismatch vs challenge reference (${ref.relation.rows.length} expected rows)</span>`;
			}
		} catch (err) {
			evalOutHtml = `<span class="status-pill fail">${escapeHtml(String(err))}</span>`;
		}

		const opSymbols = ["σ", "π", "ρ", "∪", "∩", "−", "⨯", "⨝", "⋉", "▷", "÷"];
		container.innerHTML = `
			<div class="card">
				<h2>Relational Algebra Live Evaluator &amp; SQL Compiler</h2>
				<p class="muted">Replaces external RelaX right inside the browser. Try Relational Division (<code>÷</code>), Anti-Join (<code>▷</code>), or Multi-Agency Route Reconciliation!</p>
				<div style="display:flex;gap:0.75rem;flex-wrap:wrap;align-items:center;margin-top:0.5rem;">
					<label class="muted">Schema Preset:
						<select class="ctrl" id="ra-preset">
							<option value="taxi" ${raPreset === "taxi" ? "selected" : ""}>Taxi ISA Fleet</option>
							<option value="estradas" ${raPreset === "estradas" ? "selected" : ""}>Estradas Route Reconciliation</option>
							<option value="antiviral" ${raPreset === "antiviral" ? "selected" : ""}>Antiviral Trials</option>
						</select>
					</label>
					<label class="muted">Challenge Puzzle:
						<select class="ctrl" id="ra-challenge">
							${RA_CHALLENGES.map((c) => `<option value="${c.id}" ${c.id === raChallengeId ? "selected" : ""}>${escapeHtml(c.title)}</option>`).join("")}
						</select>
					</label>
					${verdictHtml}
				</div>
				${challenge ? `<p style="margin:0.5rem 0 0.25rem;font-size:0.88rem;"><strong>Goal:</strong> ${escapeHtml(challenge.prompt)}</p>` : ""}
				<div class="op-bar">
					${opSymbols.map((op) => `<button class="btn sm op-ins" data-op="${op}">${op}</button>`).join("")}
					<button class="btn sm primary" id="ra-run">Evaluate Expression</button>
				</div>
				<textarea class="code-input" id="ra-input" rows="3">${escapeHtml(raExpr)}</textarea>
			</div>
			<div class="grid-2">
				<div class="card">
					<h3>Evaluated Relation</h3>
					${evalOutHtml}
					<h3 style="margin-top:1rem;">Compiled ANSI SQL (Double NOT EXISTS for ÷)</h3>
					<pre class="code-out">${escapeHtml(sqlOut)}</pre>
				</div>
				<div class="card">
					<h3>AST Execution Plan &amp; Intermediate Cardinalities</h3>
					${treeSvg}
					<h3 style="margin-top:0.85rem;">Available Relations in "${escapeHtml(raPreset)}"</h3>
					<p class="muted">${Object.values(env)
						.map((r) => `<code>${r.name}(${r.columns.join(", ")})</code> [${r.rows.length}]`)
						.join(" · ")}</p>
				</div>
			</div>
		`;

		container.querySelector("#ra-preset")?.addEventListener("change", (e) => {
			raPreset = (e.target as HTMLSelectElement).value;
			const firstRel = Object.keys(RA_PRESETS[raPreset] ?? {})[0] ?? "cliente";
			raExpr = firstRel;
			render();
		});
		container.querySelector("#ra-challenge")?.addEventListener("change", (e) => {
			const id = (e.target as HTMLSelectElement).value;
			const ch = RA_CHALLENGES.find((c) => c.id === id);
			if (ch) {
				raChallengeId = ch.id;
				raPreset = ch.preset;
				raExpr = ch.starterExpr;
				render();
			}
		});
		container.querySelectorAll<HTMLButtonElement>(".op-ins").forEach((btn) => {
			btn.addEventListener("click", () => {
				const ta = container.querySelector<HTMLTextAreaElement>("#ra-input");
				if (!ta) return;
				const op = btn.dataset.op ?? "";
				const pos = ta.selectionStart ?? ta.value.length;
				ta.value = `${ta.value.slice(0, pos)} ${op} ${ta.value.slice(pos)}`;
				raExpr = ta.value;
				ta.focus();
			});
		});
		container.querySelector("#ra-run")?.addEventListener("click", () => {
			const ta = container.querySelector<HTMLTextAreaElement>("#ra-input");
			if (ta) raExpr = ta.value;
			render();
		});
	}

	function renderGraphsTab(container: HTMLElement): void {
		const preset = NETWORK_PRESETS[graphPresetId] ?? NETWORK_PRESETS.pharma;
		if (!preset) return;
		if (!preset.nodes.some((n) => n.id === graphStart)) graphStart = preset.nodes[0]?.id ?? "";
		if (!preset.nodes.some((n) => n.id === graphEnd))
			graphEnd = preset.nodes[preset.nodes.length - 1]?.id ?? "";

		const analysis = analyzeNetwork(preset, graphAlpha);
		const path = shortestPathBFS(preset.nodes, preset.edges, graphStart, graphEnd);
		const pathPairs = new Set<string>();
		for (let i = 0; i + 1 < path.length; i++) {
			pathPairs.add(`${path[i]}|${path[i + 1]}`);
			pathPairs.add(`${path[i + 1]}|${path[i]}`);
		}

		const metricMap =
			graphSizeBy === "pagerank"
				? analysis.pagerank
				: graphSizeBy === "betweenness"
					? analysis.betweenness
					: analysis.degree;
		const maxMetric = Math.max(...Object.values(metricMap), 0.001);

		const edgesSvg = preset.edges
			.map((e) => {
				const s = preset.nodes.find((n) => n.id === e.source);
				const t = preset.nodes.find((n) => n.id === e.target);
				if (!s || !t) return "";
				const onPath = pathPairs.has(`${e.source}|${e.target}`);
				return `<line x1="${s.x}" y1="${s.y}" x2="${t.x}" y2="${t.y}" stroke="${onPath ? "#f59e0b" : "#475569"}" stroke-width="${onPath ? 3.5 : 1.5}" stroke-opacity="${onPath ? 1 : 0.7}"/>`;
			})
			.join("");

		const nodesSvg = preset.nodes
			.map((n) => {
				const val = metricMap[n.id] ?? 0;
				const r = 12 + (val / maxMetric) * 14;
				const color =
					COMM_COLORS[(analysis.communities[n.id] ?? 0) % COMM_COLORS.length] ?? "#3b82f6";
				const inPath = path.includes(n.id);
				return `<g>
					<circle cx="${n.x}" cy="${n.y}" r="${r.toFixed(1)}" fill="${color}" stroke="${inPath ? "#f59e0b" : "#f8fafc"}" stroke-width="${inPath ? 3 : 1.5}"/>
					<text x="${n.x}" y="${n.y + r + 13}" text-anchor="middle" fill="#e2e8f0" font-size="10.5" font-weight="600">${escapeHtml(n.label)}</text>
				</g>`;
			})
			.join("");

		const bipRows = projectBipartiteWeights(graphBipMode).slice(0, 6);
		const maxBip = Math.max(...bipRows.map((b) => b.weight), 0.001);

		container.innerHTML = `
			<div class="card">
				<h2>Property Graphs, PageRank &amp; Biomedical Network Science</h2>
				<p class="muted">${escapeHtml(preset.description)} · Greedy Modularity <strong>Q = ${analysis.modularityQ.toFixed(3)}</strong> · Shortest path (${escapeHtml(graphStart)} → ${escapeHtml(graphEnd)}): <strong>${path.length ? path.join(" → ") : "No path"}</strong></p>
				<div style="display:flex;gap:0.75rem;flex-wrap:wrap;align-items:center;">
					<select class="ctrl" id="g-preset">
						${Object.values(NETWORK_PRESETS)
							.map(
								(p) =>
									`<option value="${p.id}" ${p.id === graphPresetId ? "selected" : ""}>${escapeHtml(p.title)}</option>`,
							)
							.join("")}
					</select>
					<label class="muted">Size by:
						<select class="ctrl" id="g-size">
							<option value="pagerank" ${graphSizeBy === "pagerank" ? "selected" : ""}>PageRank</option>
							<option value="betweenness" ${graphSizeBy === "betweenness" ? "selected" : ""}>Betweenness</option>
							<option value="degree" ${graphSizeBy === "degree" ? "selected" : ""}>Degree</option>
						</select>
					</label>
					<label class="muted">PageRank α = <strong>${graphAlpha.toFixed(2)}</strong>
						<input type="range" id="g-alpha" min="0.10" max="0.99" step="0.01" value="${graphAlpha}" />
					</label>
					<label class="muted">Path:
						<select class="ctrl" id="g-start">${preset.nodes.map((n) => `<option value="${n.id}" ${n.id === graphStart ? "selected" : ""}>${escapeHtml(n.label)}</option>`).join("")}</select>
						→
						<select class="ctrl" id="g-end">${preset.nodes.map((n) => `<option value="${n.id}" ${n.id === graphEnd ? "selected" : ""}>${escapeHtml(n.label)}</option>`).join("")}</select>
					</label>
				</div>
			</div>
			<div class="grid-2">
				<div class="card">
					<h3>Interactive Network Map (Color = Community, Gold = Shortest Path)</h3>
					<svg class="viz" viewBox="0 0 640 390">${edgesSvg}${nodesSvg}</svg>
				</div>
				<div class="card">
					<h3>NHANES Fishbone Bipartite Projection Weighting</h3>
					<p class="muted">Compare how Raw Co-Occurrence (BᵀB) vs. Newman Hyperbolic vs. Cosine Normalization rank abnormal blood-panel pairs.</p>
					<div class="op-bar">
						<button class="btn sm ${graphBipMode === "raw" ? "primary" : ""}" data-bip="raw">Raw BᵀB</button>
						<button class="btn sm ${graphBipMode === "newman" ? "primary" : ""}" data-bip="newman">Newman Hyperbolic</button>
						<button class="btn sm ${graphBipMode === "cosine" ? "primary" : ""}" data-bip="cosine">Cosine Normalized</button>
					</div>
					${bipRows
						.map(
							(b) => `<div class="bar-row">
								<span style="width:110px;">${escapeHtml(b.pair)}</span>
								<div class="bar-track"><div class="bar-fill" style="width:${((b.weight / maxBip) * 100).toFixed(1)}%"></div></div>
								<strong style="width:48px;text-align:right;">${b.weight}</strong>
							</div>`,
						)
						.join("")}
				</div>
			</div>
		`;

		container.querySelector("#g-preset")?.addEventListener("change", (e) => {
			graphPresetId = (e.target as HTMLSelectElement).value;
			render();
		});
		container.querySelector("#g-size")?.addEventListener("change", (e) => {
			graphSizeBy = (e.target as HTMLSelectElement).value as "pagerank" | "betweenness" | "degree";
			render();
		});
		container.querySelector("#g-alpha")?.addEventListener("input", (e) => {
			graphAlpha = Number((e.target as HTMLInputElement).value);
			render();
		});
		container.querySelector("#g-start")?.addEventListener("change", (e) => {
			graphStart = (e.target as HTMLSelectElement).value;
			render();
		});
		container.querySelector("#g-end")?.addEventListener("change", (e) => {
			graphEnd = (e.target as HTMLSelectElement).value;
			render();
		});
		container.querySelectorAll<HTMLButtonElement>("[data-bip]").forEach((btn) => {
			btn.addEventListener("click", () => {
				graphBipMode = btn.dataset.bip as "raw" | "newman" | "cosine";
				render();
			});
		});
	}

	function renderVectorTab(container: HTMLElement): void {
		const results = hybridRRFSearch([...selectedSymptoms], vecAlpha).slice(0, 7);
		const topNames = new Set(results.slice(0, 3).map((r) => r.disease));
		const maxRrf = Math.max(...results.map((r) => r.rrfScore), 0.001);

		const sysColors: Record<string, string> = {
			Cardiovascular: "#f43f5e",
			Respiratory: "#3b82f6",
			Gastrointestinal: "#f59e0b",
			Urinary: "#14b8a6",
			Neurologic: "#8b5cf6",
		};

		const pcaSvg = HEALTH_KG_DISEASES.map((d) => {
			const cx = 260 + d.pca2d[0] * 210;
			const cy = 175 - d.pca2d[1] * 140;
			const isTop = topNames.has(d.name);
			const col = sysColors[d.system] ?? "#94a3b8";
			return `<g>
				<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isTop ? 9 : 5.5}" fill="${col}" stroke="${isTop ? "#ffffff" : "none"}" stroke-width="2"/>
				<text x="${(cx + 8).toFixed(1)}" y="${(cy + 3).toFixed(1)}" fill="${isTop ? "#f8fafc" : "#94a3b8"}" font-size="${isTop ? 10.5 : 9}" font-weight="${isTop ? 700 : 400}">${escapeHtml(d.name)}</text>
			</g>`;
		}).join("");

		container.innerHTML = `
			<div class="card">
				<h2>Health Knowledge Graph Hybrid Vector + Symbolic Search (DuckDB 06-dbvec)</h2>
				<p class="muted">Toggle clinical symptoms and slide <strong>Hybrid RRF α</strong> between pure Symbolic IDF-Incidence SQL (α=0) and pure Vector Cosine Similarity (α=1).</p>
				<div class="chip-bar">
					${ALL_SYMPTOMS.map((s) => `<button class="chip ${selectedSymptoms.has(s) ? "selected" : ""}" data-sym="${s}">${s}</button>`).join("")}
				</div>
				<label class="muted">Hybrid Fusion α (Vector Weight): <strong>${vecAlpha.toFixed(2)}</strong>
					<input type="range" id="v-alpha" min="0" max="1" step="0.05" value="${vecAlpha}" />
				</label>
			</div>
			<div class="grid-2">
				<div class="card">
					<h3>Top Candidate Differential Diagnosis (Reciprocal Rank Fusion)</h3>
					${
						results.length === 0
							? `<p class="muted">Select at least one symptom above.</p>`
							: results
									.map(
										(r) => `<div class="bar-row">
											<span style="width:170px;"><strong>${escapeHtml(r.disease)}</strong><br/><span class="muted">sym#${r.symbolicRank ?? "—"} · vec#${r.vectorRank} · cos=${r.cosineSim}</span></span>
											<div class="bar-track"><div class="bar-fill" style="width:${((r.rrfScore / maxRrf) * 100).toFixed(1)}%"></div></div>
											<strong style="width:62px;text-align:right;">${r.rrfScore.toFixed(4)}</strong>
										</div>`,
									)
									.join("")
					}
				</div>
				<div class="card">
					<h3>2D PCA Disease Embedding Space (Top-3 Highlighted)</h3>
					<svg class="viz" viewBox="0 0 540 345">${pcaSvg}</svg>
				</div>
			</div>
		`;

		container.querySelectorAll<HTMLButtonElement>("[data-sym]").forEach((btn) => {
			btn.addEventListener("click", () => {
				const sym = btn.dataset.sym ?? "";
				if (selectedSymptoms.has(sym)) selectedSymptoms.delete(sym);
				else selectedSymptoms.add(sym);
				render();
			});
		});
		container.querySelector("#v-alpha")?.addEventListener("input", (e) => {
			vecAlpha = Number((e.target as HTMLInputElement).value);
			render();
		});
	}

	function renderAgentsTab(container: HTMLElement): void {
		const triage = runPubSubTriage(cabotCustomText);
		const sqlTrace = simulateTextToSQLRepair(sqlScenario);

		// Build highlighted clinical text
		let highlighted = "";
		let cursor = 0;
		for (const sp of triage.spans) {
			highlighted += escapeHtml(cabotCustomText.slice(cursor, sp.start));
			const cls =
				sp.category === "polysemy_filtered"
					? "span-polysemy"
					: sp.category === "treatment"
						? "span-drug"
						: sp.negated
							? "span-negated"
							: "span-affirmed";
			const tag =
				sp.category === "polysemy_filtered" ? " [polysemy ignored]" : sp.negated ? " [NEG]" : "";
			highlighted += `<span class="${cls}">${escapeHtml(sp.text)}${tag}</span>`;
			cursor = sp.end;
		}
		highlighted += escapeHtml(cabotCustomText.slice(cursor));

		container.innerHTML = `
			<div class="grid-2">
				<div class="card">
					<h2>Neuro-Symbolic Clinical Pub/Sub Triage (Cabot + Prolog)</h2>
					<select class="ctrl" id="cabot-sel" style="margin-bottom:0.5rem;">
						${CABOT_PRESETS.map((c, idx) => `<option value="${idx}" ${idx === cabotIdx ? "selected" : ""}>${escapeHtml(c.title)}</option>`).join("")}
					</select>
					<textarea class="code-input" id="cabot-text" rows="4">${escapeHtml(cabotCustomText)}</textarea>
					<div style="margin:0.45rem 0;">
						<button class="btn sm primary" id="run-triage">Run Pub/Sub Pipeline</button>
					</div>
					<div class="ner-highlight">${highlighted}</div>
					<p style="margin:0.65rem 0 0.25rem;">
						<strong>Prolog Alerts:</strong>
						${triage.prologAlerts
							.map(
								(a) =>
									`<span class="status-pill ${a === "routine_outpatient" ? "pass" : "fail"}">${escapeHtml(a)}</span>`,
							)
							.join(" ")}
					</p>
					<p class="muted"><strong>Top Hybrid Vector Dx:</strong> ${triage.topDifferential.map((d) => `${d.disease} (cos=${d.cosineSim})`).join(" · ")}</p>
					<pre class="code-out">${escapeHtml(triage.busEvents.join("\n"))}</pre>
				</div>
				<div class="card">
					<h2>Self-Correcting 4-Agent Text-to-SQL Loop</h2>
					<p class="muted">Watch SchemaPruner → SQLGenerator → Read-Only Guardrail + DuckDB Executor → SemanticVerifier catch schema hallucinations and block SQL injection.</p>
					<div class="op-bar">
						<button class="btn sm ${sqlScenario === "cold" ? "primary" : ""}" data-sql="cold">Health KG Column Repair</button>
						<button class="btn sm ${sqlScenario === "taxi" ? "primary" : ""}" data-sql="taxi">Taxi Table Typo Repair</button>
						<button class="btn sm ${sqlScenario === "injection" ? "primary" : ""}" data-sql="injection">SQL Injection Block</button>
					</div>
					${sqlTrace
						.map(
							(
								st,
							) => `<div style="margin:0.5rem 0;padding:0.55rem 0.7rem;border:1px solid var(--border);border-radius:0.5rem;background:var(--surface-alt);">
								<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.25rem;">
									<strong>Attempt ${st.attempt} · ${escapeHtml(st.agent)}</strong>
									<span class="status-pill ${st.status === "pass" ? "pass" : st.status === "fail" ? "fail" : "warn"}">${st.status.toUpperCase()}</span>
								</div>
								<code style="font-size:0.8rem;word-break:break-word;">${escapeHtml(st.detail)}</code>
							</div>`,
						)
						.join("")}
				</div>
			</div>
		`;

		container.querySelector("#cabot-sel")?.addEventListener("change", (e) => {
			cabotIdx = Number((e.target as HTMLSelectElement).value);
			cabotCustomText = CABOT_PRESETS[cabotIdx]?.text ?? "";
			render();
		});
		container.querySelector("#run-triage")?.addEventListener("click", () => {
			const ta = container.querySelector<HTMLTextAreaElement>("#cabot-text");
			if (ta) cabotCustomText = ta.value;
			render();
		});
		container.querySelectorAll<HTMLButtonElement>("[data-sql]").forEach((btn) => {
			btn.addEventListener("click", () => {
				sqlScenario = btn.dataset.sql as "cold" | "taxi" | "injection";
				render();
			});
		});
	}

	window.addEventListener("hashchange", () => {
		const next = window.location.hash.replace("#", "") as TabId;
		if (["algebra", "graphs", "vectordb", "agents"].includes(next)) {
			activeTab = next;
			render();
		}
	});
	render();
}

mountApp();
