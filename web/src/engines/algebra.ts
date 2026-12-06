export type Scalar = string | number | boolean | null;

export interface Relation {
	name: string;
	columns: string[];
	rows: Scalar[][];
}

export interface PlanTrace {
	operator: string;
	detail: string;
	rowCount: number;
	columns: string[];
	children: PlanTrace[];
}

export interface RAEvalResult {
	relation: Relation;
	trace: PlanTrace;
	sql: string;
}

export interface RAChallenge {
	id: string;
	title: string;
	preset: keyof typeof RA_PRESETS;
	prompt: string;
	starterExpr: string;
	referenceExpr: string;
}

type TokenKind =
	| "SIGMA"
	| "PI"
	| "RHO"
	| "UNION"
	| "INTERSECT"
	| "DIFF"
	| "CROSS"
	| "JOIN"
	| "SEMIJOIN"
	| "ANTIJOIN"
	| "DIV"
	| "AND"
	| "OR"
	| "NOT"
	| "NULL"
	| "CMP"
	| "ARROW"
	| "IDENT"
	| "STR"
	| "NUM"
	| "("
	| ")"
	| "["
	| "]"
	| ","
	| "EOF";

interface Token {
	kind: TokenKind;
	text: string;
}

type ValueNode =
	| { kind: "col"; value: string }
	| { kind: "str"; value: string }
	| { kind: "num"; value: number }
	| { kind: "null"; value: null };

type PredNode =
	| { kind: "cmp"; left: ValueNode; op: string; right: ValueNode }
	| { kind: "logic"; op: "AND" | "OR"; left: PredNode; right: PredNode }
	| { kind: "not"; inner: PredNode };

type ExprNode =
	| { kind: "rel"; name: string }
	| { kind: "select"; pred: PredNode; child: ExprNode }
	| { kind: "project"; cols: string[]; child: ExprNode }
	| { kind: "rename"; newName: string | null; colMap: [string, string][]; child: ExprNode }
	| {
			kind: "binary";
			op: "union" | "intersect" | "diff" | "cross" | "join" | "semijoin" | "antijoin" | "div";
			left: ExprNode;
			right: ExprNode;
			pred?: PredNode;
	  };

const UNICODE_OPS: Record<string, TokenKind> = {
	σ: "SIGMA",
	π: "PI",
	ρ: "RHO",
	"∪": "UNION",
	"∩": "INTERSECT",
	"−": "DIFF",
	"⨯": "CROSS",
	"×": "CROSS",
	"⨝": "JOIN",
	"⋉": "SEMIJOIN",
	"▷": "ANTIJOIN",
	"÷": "DIV",
};

const KEYWORDS: Record<string, TokenKind> = {
	sigma: "SIGMA",
	select: "SIGMA",
	pi: "PI",
	project: "PI",
	rho: "RHO",
	rename: "RHO",
	union: "UNION",
	intersect: "INTERSECT",
	diff: "DIFF",
	minus: "DIFF",
	cross: "CROSS",
	join: "JOIN",
	semijoin: "SEMIJOIN",
	antijoin: "ANTIJOIN",
	div: "DIV",
	and: "AND",
	or: "OR",
	not: "NOT",
	null: "NULL",
};

function tokenize(src: string): Token[] {
	const tokens: Token[] = [];
	let i = 0;
	while (i < src.length) {
		const ch = src[i] ?? "";
		if (/\s/.test(ch)) {
			i++;
			continue;
		}
		const uni = UNICODE_OPS[ch];
		if (uni) {
			tokens.push({ kind: uni, text: ch });
			i++;
			continue;
		}
		const two = src.slice(i, i + 2);
		if (two === "<=" || two === ">=" || two === "!=" || two === "<>" || two === "->") {
			tokens.push({ kind: two === "->" ? "ARROW" : "CMP", text: two === "<>" ? "!=" : two });
			i += 2;
			continue;
		}
		if (ch === "=" || ch === "<" || ch === ">") {
			tokens.push({ kind: "CMP", text: ch });
			i++;
			continue;
		}
		if (ch === "-") {
			tokens.push({ kind: "DIFF", text: "-" });
			i++;
			continue;
		}
		if (ch === "(" || ch === ")" || ch === "[" || ch === "]" || ch === ",") {
			tokens.push({ kind: ch, text: ch });
			i++;
			continue;
		}
		if (ch === "'" || ch === '"') {
			const q = ch;
			i++;
			let s = "";
			while (i < src.length && src[i] !== q) {
				s += src[i];
				i++;
			}
			if (i >= src.length) {
				throw new Error("Unterminated string literal");
			}
			i++;
			tokens.push({ kind: "STR", text: s });
			continue;
		}
		if (/[0-9]/.test(ch)) {
			const start = i;
			while (i < src.length && /[0-9.]/.test(src[i] ?? "")) i++;
			tokens.push({ kind: "NUM", text: src.slice(start, i) });
			continue;
		}
		if (/[A-Za-z_]/.test(ch)) {
			const start = i;
			while (i < src.length && /[A-Za-z0-9_.]/.test(src[i] ?? "")) i++;
			const word = src.slice(start, i);
			const kw = !word.includes(".") ? KEYWORDS[word.toLowerCase()] : undefined;
			tokens.push({ kind: kw ?? "IDENT", text: word });
			continue;
		}
		throw new Error(`Unexpected character '${ch}' at index ${i}`);
	}
	tokens.push({ kind: "EOF", text: "" });
	return tokens;
}

class Parser {
	private tokens: Token[];
	private pos = 0;

	constructor(tokens: Token[]) {
		this.tokens = tokens;
	}

	private peek(): Token {
		return this.tokens[this.pos] ?? { kind: "EOF", text: "" };
	}

	private consume(expected?: TokenKind): Token {
		const tok = this.peek();
		if (expected && tok.kind !== expected) {
			throw new Error(`Expected ${expected}, got ${tok.kind} ('${tok.text}')`);
		}
		this.pos++;
		return tok;
	}

	parse(): ExprNode {
		const node = this.parseSet();
		if (this.peek().kind !== "EOF") {
			throw new Error(`Unexpected token '${this.peek().text}'`);
		}
		return node;
	}

	private parseSet(): ExprNode {
		let left = this.parseJoin();
		while (
			this.peek().kind === "UNION" ||
			this.peek().kind === "INTERSECT" ||
			this.peek().kind === "DIFF"
		) {
			const tok = this.consume();
			const right = this.parseJoin();
			left = {
				kind: "binary",
				op: tok.kind.toLowerCase() as "union" | "intersect" | "diff",
				left,
				right,
			};
		}
		return left;
	}

	private parseJoin(): ExprNode {
		let left = this.parseUnary();
		while (
			this.peek().kind === "CROSS" ||
			this.peek().kind === "JOIN" ||
			this.peek().kind === "SEMIJOIN" ||
			this.peek().kind === "ANTIJOIN" ||
			this.peek().kind === "DIV"
		) {
			const tok = this.consume();
			let pred: PredNode | undefined;
			if (tok.kind === "JOIN" && this.peek().kind === "[") {
				this.consume("[");
				pred = this.parseOr();
				this.consume("]");
			}
			const right = this.parseUnary();
			left = {
				kind: "binary",
				op: tok.kind.toLowerCase() as "cross" | "join" | "semijoin" | "antijoin" | "div",
				left,
				right,
				pred,
			};
		}
		return left;
	}

	private parseUnary(): ExprNode {
		const k = this.peek().kind;
		if (k === "SIGMA") {
			this.consume("SIGMA");
			let pred: PredNode;
			if (this.peek().kind === "[") {
				this.consume("[");
				pred = this.parseOr();
				this.consume("]");
			} else {
				pred = this.parseOr();
			}
			this.consume("(");
			const child = this.parseSet();
			this.consume(")");
			return { kind: "select", pred, child };
		}
		if (k === "PI") {
			this.consume("PI");
			const bracketed = this.peek().kind === "[";
			if (bracketed) this.consume("[");
			const cols: string[] = [this.consume("IDENT").text];
			while (this.peek().kind === ",") {
				this.consume(",");
				cols.push(this.consume("IDENT").text);
			}
			if (bracketed) this.consume("]");
			this.consume("(");
			const child = this.parseSet();
			this.consume(")");
			return { kind: "project", cols, child };
		}
		if (k === "RHO") {
			this.consume("RHO");
			const bracketed = this.peek().kind === "[";
			if (bracketed) this.consume("[");
			let newName: string | null = null;
			const colMap: [string, string][] = [];
			const first = this.consume("IDENT").text;
			if (this.peek().kind === "ARROW") {
				this.consume("ARROW");
				colMap.push([first, this.consume("IDENT").text]);
				while (this.peek().kind === ",") {
					this.consume(",");
					const a = this.consume("IDENT").text;
					this.consume("ARROW");
					colMap.push([a, this.consume("IDENT").text]);
				}
			} else {
				newName = first;
			}
			if (bracketed) this.consume("]");
			this.consume("(");
			const child = this.parseSet();
			this.consume(")");
			return { kind: "rename", newName, colMap, child };
		}
		if (k === "(") {
			this.consume("(");
			const inner = this.parseSet();
			this.consume(")");
			return inner;
		}
		if (k === "IDENT") {
			return { kind: "rel", name: this.consume("IDENT").text };
		}
		throw new Error(`Unexpected token '${this.peek().text}'`);
	}

	private parseOr(): PredNode {
		let left = this.parseAnd();
		while (this.peek().kind === "OR") {
			this.consume("OR");
			left = { kind: "logic", op: "OR", left, right: this.parseAnd() };
		}
		return left;
	}

	private parseAnd(): PredNode {
		let left = this.parseNot();
		while (this.peek().kind === "AND") {
			this.consume("AND");
			left = { kind: "logic", op: "AND", left, right: this.parseNot() };
		}
		return left;
	}

	private parseNot(): PredNode {
		if (this.peek().kind === "NOT") {
			this.consume("NOT");
			return { kind: "not", inner: this.parseNot() };
		}
		const left = this.parseVal();
		const op = this.consume("CMP").text;
		const right = this.parseVal();
		return { kind: "cmp", left, op, right };
	}

	private parseVal(): ValueNode {
		const tok = this.peek();
		if (tok.kind === "IDENT") {
			this.consume("IDENT");
			return { kind: "col", value: tok.text };
		}
		if (tok.kind === "STR") {
			this.consume("STR");
			return { kind: "str", value: tok.text };
		}
		if (tok.kind === "NUM") {
			this.consume("NUM");
			return { kind: "num", value: Number(tok.text) };
		}
		if (tok.kind === "NULL") {
			this.consume("NULL");
			return { kind: "null", value: null };
		}
		throw new Error(`Expected value, got '${tok.text}'`);
	}
}

function dedupRows(rows: Scalar[][]): Scalar[][] {
	const seen = new Set<string>();
	const out: Scalar[][] = [];
	for (const r of rows) {
		const key = JSON.stringify(r);
		if (!seen.has(key)) {
			seen.add(key);
			out.push(r);
		}
	}
	return out.sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b)));
}

function predToStr(p: PredNode): string {
	if (p.kind === "logic") return `(${predToStr(p.left)} ${p.op} ${predToStr(p.right)})`;
	if (p.kind === "not") return `NOT (${predToStr(p.inner)})`;
	const fmt = (v: ValueNode) =>
		v.kind === "str" ? `'${v.value}'` : v.kind === "null" ? "NULL" : String(v.value);
	return `${fmt(p.left)} ${p.op} ${fmt(p.right)}`;
}

function evalPred(p: PredNode, rowMap: Map<string, Scalar>): boolean {
	if (p.kind === "logic") {
		return p.op === "AND"
			? evalPred(p.left, rowMap) && evalPred(p.right, rowMap)
			: evalPred(p.left, rowMap) || evalPred(p.right, rowMap);
	}
	if (p.kind === "not") return !evalPred(p.inner, rowMap);
	const val = (v: ValueNode): Scalar => {
		if (v.kind !== "col") return v.value;
		if (rowMap.has(v.value)) return rowMap.get(v.value) ?? null;
		const short = v.value.split(".").pop() ?? v.value;
		for (const [k, rv] of rowMap.entries()) {
			if (k === short || k.endsWith(`.${short}`)) return rv;
		}
		throw new Error(`Unknown column '${v.value}'`);
	};
	const lv = val(p.left);
	const rv = val(p.right);
	if (p.left.kind === "null" || p.right.kind === "null") {
		return p.op === "=" ? (lv === null) === (rv === null) : (lv === null) !== (rv === null);
	}
	if (lv === null || rv === null) return false;
	if (p.op === "=") return lv === rv;
	if (p.op === "!=") return lv !== rv;
	if (typeof lv === "number" && typeof rv === "number") {
		if (p.op === "<") return lv < rv;
		if (p.op === "<=") return lv <= rv;
		if (p.op === ">") return lv > rv;
		if (p.op === ">=") return lv >= rv;
	}
	if (typeof lv === "string" && typeof rv === "string") {
		if (p.op === "<") return lv < rv;
		if (p.op === "<=") return lv <= rv;
		if (p.op === ">") return lv > rv;
		if (p.op === ">=") return lv >= rv;
	}
	return false;
}

function evalNode(
	node: ExprNode,
	env: Record<string, Relation>,
	aliasCounter: { n: number },
): RAEvalResult {
	const nextAlias = () => {
		aliasCounter.n += 1;
		return `q${aliasCounter.n}`;
	};

	if (node.kind === "rel") {
		const rel = env[node.name];
		if (!rel) throw new Error(`Unknown relation '${node.name}'`);
		return {
			relation: { name: rel.name, columns: [...rel.columns], rows: dedupRows(rel.rows) },
			trace: {
				operator: "Scan",
				detail: rel.name,
				rowCount: rel.rows.length,
				columns: rel.columns,
				children: [],
			},
			sql: `SELECT DISTINCT * FROM ${rel.name}`,
		};
	}

	if (node.kind === "select") {
		const child = evalNode(node.child, env, aliasCounter);
		const kept = child.relation.rows.filter((r) => {
			const m = new Map<string, Scalar>();
			child.relation.columns.forEach((c, idx) => {
				m.set(c, r[idx] ?? null);
			});
			return evalPred(node.pred, m);
		});
		const rel: Relation = {
			name: child.relation.name,
			columns: child.relation.columns,
			rows: dedupRows(kept),
		};
		const pStr = predToStr(node.pred);
		return {
			relation: rel,
			trace: {
				operator: "σ Select",
				detail: pStr,
				rowCount: rel.rows.length,
				columns: rel.columns,
				children: [child.trace],
			},
			sql: `SELECT DISTINCT * FROM (${child.sql}) AS ${nextAlias()} WHERE ${pStr}`,
		};
	}

	if (node.kind === "project") {
		const child = evalNode(node.child, env, aliasCounter);
		const idxs = node.cols.map((c) => {
			const i = child.relation.columns.indexOf(c);
			if (i === -1)
				throw new Error(`Unknown column '${c}' in [${child.relation.columns.join(", ")}]`);
			return i;
		});
		const rows = dedupRows(child.relation.rows.map((r) => idxs.map((i) => r[i] ?? null)));
		const rel: Relation = { name: child.relation.name, columns: node.cols, rows };
		return {
			relation: rel,
			trace: {
				operator: "π Project",
				detail: node.cols.join(", "),
				rowCount: rows.length,
				columns: node.cols,
				children: [child.trace],
			},
			sql: `SELECT DISTINCT ${node.cols.join(", ")} FROM (${child.sql}) AS ${nextAlias()}`,
		};
	}

	if (node.kind === "rename") {
		const child = evalNode(node.child, env, aliasCounter);
		const cmap = new Map(node.colMap);
		const newCols = child.relation.columns.map((c) => cmap.get(c) ?? c);
		const newName = node.newName ?? child.relation.name;
		const rel: Relation = { name: newName, columns: newCols, rows: child.relation.rows };
		const sel = child.relation.columns
			.map((c) => (cmap.has(c) ? `${c} AS ${cmap.get(c)}` : c))
			.join(", ");
		return {
			relation: rel,
			trace: {
				operator: "ρ Rename",
				detail: newName,
				rowCount: rel.rows.length,
				columns: newCols,
				children: [child.trace],
			},
			sql: `SELECT DISTINCT ${sel} FROM (${child.sql}) AS ${newName}`,
		};
	}

	// Binary ops
	const L = evalNode(node.left, env, aliasCounter);
	const R = evalNode(node.right, env, aliasCounter);
	const lrel = L.relation;
	const rrel = R.relation;

	if (node.op === "union" || node.op === "intersect" || node.op === "diff") {
		if (lrel.columns.length !== rrel.columns.length) {
			throw new Error(`Set op '${node.op}' requires matching arity`);
		}
		const rSet = new Set(rrel.rows.map((r) => JSON.stringify(r)));
		let rows: Scalar[][];
		let opLabel: string;
		let sqlKw: string;
		if (node.op === "union") {
			rows = dedupRows([...lrel.rows, ...rrel.rows]);
			opLabel = "∪ Union";
			sqlKw = "UNION";
		} else if (node.op === "intersect") {
			rows = dedupRows(lrel.rows.filter((r) => rSet.has(JSON.stringify(r))));
			opLabel = "∩ Intersect";
			sqlKw = "INTERSECT";
		} else {
			rows = dedupRows(lrel.rows.filter((r) => !rSet.has(JSON.stringify(r))));
			opLabel = "− Diff";
			sqlKw = "EXCEPT";
		}
		const rel: Relation = { name: lrel.name, columns: lrel.columns, rows };
		return {
			relation: rel,
			trace: {
				operator: opLabel,
				detail: `${lrel.name}, ${rrel.name}`,
				rowCount: rows.length,
				columns: rel.columns,
				children: [L.trace, R.trace],
			},
			sql: `(${L.sql}) ${sqlKw} (${R.sql})`,
		};
	}

	if (node.op === "cross") {
		const lcols = lrel.columns.map((c) => (rrel.columns.includes(c) ? `${lrel.name}.${c}` : c));
		const rcols = rrel.columns.map((c) => (lrel.columns.includes(c) ? `${rrel.name}.${c}` : c));
		const cols = [...lcols, ...rcols];
		const rows: Scalar[][] = [];
		for (const lr of lrel.rows) {
			for (const rr of rrel.rows) rows.push([...lr, ...rr]);
		}
		const rel: Relation = {
			name: `${lrel.name}_x_${rrel.name}`,
			columns: cols,
			rows: dedupRows(rows),
		};
		return {
			relation: rel,
			trace: {
				operator: "⨯ Cross",
				detail: `${lrel.name} × ${rrel.name}`,
				rowCount: rel.rows.length,
				columns: cols,
				children: [L.trace, R.trace],
			},
			sql: `SELECT DISTINCT * FROM (${L.sql}) AS ${nextAlias()} CROSS JOIN (${R.sql}) AS ${nextAlias()}`,
		};
	}

	if (node.op === "join") {
		if (node.pred) {
			const lcols = lrel.columns.map((c) => (rrel.columns.includes(c) ? `${lrel.name}.${c}` : c));
			const rcols = rrel.columns.map((c) => (lrel.columns.includes(c) ? `${rrel.name}.${c}` : c));
			const cols = [...lcols, ...rcols];
			const rows: Scalar[][] = [];
			for (const lr of lrel.rows) {
				for (const rr of rrel.rows) {
					const combined = [...lr, ...rr];
					const m = new Map<string, Scalar>();
					cols.forEach((c, idx) => {
						m.set(c, combined[idx] ?? null);
					});
					lrel.columns.forEach((c, idx) => {
						m.set(`${lrel.name}.${c}`, lr[idx] ?? null);
					});
					rrel.columns.forEach((c, idx) => {
						m.set(`${rrel.name}.${c}`, rr[idx] ?? null);
					});
					if (evalPred(node.pred, m)) rows.push(combined);
				}
			}
			const rel: Relation = {
				name: `${lrel.name}_join_${rrel.name}`,
				columns: cols,
				rows: dedupRows(rows),
			};
			const pStr = predToStr(node.pred);
			return {
				relation: rel,
				trace: {
					operator: "⨝ ThetaJoin",
					detail: pStr,
					rowCount: rel.rows.length,
					columns: cols,
					children: [L.trace, R.trace],
				},
				sql: `SELECT DISTINCT * FROM (${L.sql}) AS ${nextAlias()} JOIN (${R.sql}) AS ${nextAlias()} ON ${pStr}`,
			};
		}
		const shared = lrel.columns.filter((c) => rrel.columns.includes(c));
		const lIdx = shared.map((c) => lrel.columns.indexOf(c));
		const rIdx = shared.map((c) => rrel.columns.indexOf(c));
		const rKeep = rrel.columns.map((c, i) => (shared.includes(c) ? -1 : i)).filter((i) => i >= 0);
		const cols = [...lrel.columns, ...rKeep.map((i) => rrel.columns[i] ?? "")];
		const rows: Scalar[][] = [];
		for (const lr of lrel.rows) {
			const lKey = lIdx.map((i) => lr[i] ?? null);
			if (lKey.some((v) => v === null)) continue;
			for (const rr of rrel.rows) {
				const rKey = rIdx.map((i) => rr[i] ?? null);
				if (JSON.stringify(lKey) === JSON.stringify(rKey)) {
					rows.push([...lr, ...rKeep.map((i) => rr[i] ?? null)]);
				}
			}
		}
		const rel: Relation = {
			name: `${lrel.name}_nat_${rrel.name}`,
			columns: cols,
			rows: dedupRows(rows),
		};
		return {
			relation: rel,
			trace: {
				operator: "⨝ NaturalJoin",
				detail: shared.join(", ") || "cross",
				rowCount: rel.rows.length,
				columns: cols,
				children: [L.trace, R.trace],
			},
			sql: `SELECT DISTINCT * FROM (${L.sql}) AS ${nextAlias()} NATURAL JOIN (${R.sql}) AS ${nextAlias()}`,
		};
	}

	if (node.op === "semijoin" || node.op === "antijoin") {
		const shared = lrel.columns.filter((c) => rrel.columns.includes(c));
		if (shared.length === 0) throw new Error(`${node.op} requires a shared column`);
		const lIdx = shared.map((c) => lrel.columns.indexOf(c));
		const rIdx = shared.map((c) => rrel.columns.indexOf(c));
		const rKeys = new Set(rrel.rows.map((rr) => JSON.stringify(rIdx.map((i) => rr[i] ?? null))));
		const rows = lrel.rows.filter((lr) => {
			const k = JSON.stringify(lIdx.map((i) => lr[i] ?? null));
			return node.op === "semijoin" ? rKeys.has(k) : !rKeys.has(k);
		});
		const rel: Relation = { name: lrel.name, columns: lrel.columns, rows: dedupRows(rows) };
		const kw = node.op === "semijoin" ? "SEMI JOIN" : "ANTI JOIN";
		return {
			relation: rel,
			trace: {
				operator: node.op === "semijoin" ? "⋉ SemiJoin" : "▷ AntiJoin",
				detail: shared.join(", "),
				rowCount: rel.rows.length,
				columns: rel.columns,
				children: [L.trace, R.trace],
			},
			sql: `SELECT DISTINCT * FROM (${L.sql}) AS ${nextAlias()} NATURAL ${kw} (${R.sql}) AS ${nextAlias()}`,
		};
	}

	// Exact Relational Division R(X, Y) ÷ S(Y)
	const yCols = rrel.columns;
	const missing = yCols.filter((c) => !lrel.columns.includes(c));
	if (missing.length > 0)
		throw new Error(`Division requires S cols [${yCols}] ⊆ R cols [${lrel.columns}]`);
	const xCols = lrel.columns.filter((c) => !yCols.includes(c));
	if (xCols.length === 0)
		throw new Error("Division requires at least one non-divisor column X in R");
	const xIdx = xCols.map((c) => lrel.columns.indexOf(c));
	const yIdx = yCols.map((c) => lrel.columns.indexOf(c));
	const sKeys = new Set(rrel.rows.map((rr) => JSON.stringify(rr)));

	const grouped = new Map<string, { xRow: Scalar[]; ys: Set<string> }>();
	for (const lr of lrel.rows) {
		const xRow = xIdx.map((i) => lr[i] ?? null);
		const xKey = JSON.stringify(xRow);
		const yKey = JSON.stringify(yIdx.map((i) => lr[i] ?? null));
		const entry = grouped.get(xKey) ?? { xRow, ys: new Set<string>() };
		entry.ys.add(yKey);
		grouped.set(xKey, entry);
	}
	const winners: Scalar[][] = [];
	for (const { xRow, ys } of grouped.values()) {
		let allCovered = true;
		for (const sk of sKeys) {
			if (!ys.has(sk)) {
				allCovered = false;
				break;
			}
		}
		if (allCovered) winners.push(xRow);
	}
	const rel: Relation = {
		name: `${lrel.name}_div_${rrel.name}`,
		columns: xCols,
		rows: dedupRows(winners),
	};
	const xList = xCols.map((c) => `r1.${c}`).join(", ");
	const xMatch = xCols.map((c) => `r2.${c} = r1.${c}`).join(" AND ");
	const yMatch = yCols.map((c) => `r2.${c} = s.${c}`).join(" AND ");
	return {
		relation: rel,
		trace: {
			operator: "÷ Division",
			detail: `∀ (${yCols.join(", ")})`,
			rowCount: rel.rows.length,
			columns: xCols,
			children: [L.trace, R.trace],
		},
		sql: `SELECT DISTINCT ${xList} FROM (${L.sql}) AS r1 WHERE NOT EXISTS (SELECT 1 FROM (${R.sql}) AS s WHERE NOT EXISTS (SELECT 1 FROM (${L.sql}) AS r2 WHERE ${xMatch} AND ${yMatch}))`,
	};
}

export function evaluateRA(expr: string, env: Record<string, Relation>): RAEvalResult {
	const ast = new Parser(tokenize(expr)).parse();
	return evalNode(ast, env, { n: 0 });
}

export function relationsEqual(a: Relation, b: Relation): boolean {
	return (
		JSON.stringify(a.columns) === JSON.stringify(b.columns) &&
		JSON.stringify(dedupRows(a.rows)) === JSON.stringify(dedupRows(b.rows))
	);
}

export const RA_PRESETS: Record<string, Record<string, Relation>> = {
	taxi: {
		cliente: {
			name: "cliente",
			columns: ["cli_id", "nome", "segmento"],
			rows: [
				[93, "Dino Tech", "empresa"],
				[345, "BioMed Labs", "empresa"],
				[1532, "Asdrubal", "particular"],
				[1755, "Doriana", "particular"],
				[1780, "Quincas", "particular"],
				[1888, "Melissa", "particular"],
			],
		},
		taxi: {
			name: "taxi",
			columns: ["placa", "marca", "modelo", "combustivel"],
			rows: [
				["DAE6534", "Ford", "Fiesta", "Flex"],
				["DKL7878", "Ford", "Focus", "Flex"],
				["KLM1234", "Toyota", "Corolla", "Hybrid"],
				["QWE4567", "BYD", "Dolphin", "Electric"],
				["KJH2345", "Honda", "Civic", "Hybrid"],
			],
		},
		corrida: {
			name: "corrida",
			columns: ["cli_id", "placa", "valor_brl"],
			rows: [
				[1755, "DAE6534", 42.5],
				[1755, "DKL7878", 59.0],
				[1755, "QWE4567", 36.0],
				[93, "DAE6534", 74.0],
				[93, "DKL7878", 55.2],
				[345, "DAE6534", 34.0],
				[345, "DKL7878", 69.8],
				[1532, "DAE6534", 29.5],
				[1780, "QWE4567", 108.5],
			],
		},
	},
	estradas: {
		trajeto_a: {
			name: "trajeto_a",
			columns: ["traj_id", "nome"],
			rows: [
				["T1", "Campinas-Santos via Bandeirantes"],
				["T2", "Campinas-Sao Paulo via Sorocaba"],
				["T3", "Campinas-Sao Paulo via Vale"],
				["T4", "Interior-Ribeirao"],
			],
		},
		segmento_a: {
			name: "segmento_a",
			columns: ["traj_id", "ordem", "est_id"],
			rows: [
				["T1", 1, "E01"],
				["T1", 2, "E02"],
				["T2", 1, "E04"],
				["T2", 2, "E05"],
				["T3", 1, "E08"],
				["T3", 2, "E09"],
				["T4", 1, "E03"],
			],
		},
		trajeto_b: {
			name: "trajeto_b",
			columns: ["traj_id", "nome"],
			rows: [
				["T1", "Campinas-Santos via Bandeirantes"],
				["T2", "Campinas-Sao Paulo via Sorocaba"],
				["T3", "Campinas-Sao Paulo via Vale"],
				["T5", "Piracicaba-Santos"],
			],
		},
		segmento_b: {
			name: "segmento_b",
			columns: ["traj_id", "ordem", "est_id"],
			rows: [
				["T1", 1, "E01"],
				["T1", 2, "E02"],
				["T2", 1, "E06"],
				["T2", 2, "E05"],
				["T3", 1, "E09"],
				["T3", 2, "E08"],
				["T5", 1, "E07"],
			],
		},
	},
	antiviral: {
		virus: {
			name: "virus",
			columns: ["virus_id", "nome", "hemorragico"],
			rows: [
				["V1", "Ebola", "sim"],
				["V2", "Marburg", "sim"],
				["V3", "Dengue Grave", "sim"],
				["V4", "Influenza A", "nao"],
			],
		},
		tratamento: {
			name: "tratamento",
			columns: ["composto", "virus_id"],
			rows: [
				["Remdesivir", "V1"],
				["Remdesivir", "V2"],
				["Remdesivir", "V3"],
				["Favipiravir", "V1"],
				["Favipiravir", "V2"],
				["Ribavirina", "V1"],
				["Ribavirina", "V2"],
				["Ribavirina", "V3"],
				["Oseltamivir", "V4"],
			],
		},
		contraindicacao: {
			name: "contraindicacao",
			columns: ["composto", "risco"],
			rows: [
				["Ribavirina", "Teratogenicidade"],
				["Favipiravir", "Hepatotoxicidade"],
			],
		},
	},
};

export const RA_CHALLENGES: RAChallenge[] = [
	{
		id: "ch1",
		title: "1. Universal Ford Riders (Division ÷)",
		preset: "taxi",
		prompt: "Return (cli_id) of clients who rode EVERY Ford model in the fleet.",
		starterExpr: "(π cli_id, modelo (corrida ⨝ taxi)) ÷ (π modelo (σ marca = 'Ford' (taxi)))",
		referenceExpr: "(π cli_id, modelo (corrida ⨝ taxi)) ÷ (π modelo (σ marca = 'Ford' (taxi)))",
	},
	{
		id: "ch2",
		title: "2. Idle Fleet Discovery (Anti-Join ▷)",
		preset: "taxi",
		prompt: "Return (placa, modelo) of taxis that have NEVER completed a ride.",
		starterExpr: "π placa, modelo (taxi ▷ corrida)",
		referenceExpr: "π placa, modelo (taxi ▷ corrida)",
	},
	{
		id: "ch3",
		title: "3. Multi-Agency Route Discrepancies (Symmetric Diff)",
		preset: "estradas",
		prompt:
			"Return (traj_id) of shared routes where ARTESP and DNIT disagree on roads or segment order.",
		starterExpr:
			"π traj_id ((((π traj_id (trajeto_a) ∩ π traj_id (trajeto_b)) ⨝ segmento_a) − ((π traj_id (trajeto_a) ∩ π traj_id (trajeto_b)) ⨝ segmento_b)) ∪ (((π traj_id (trajeto_a) ∩ π traj_id (trajeto_b)) ⨝ segmento_b) − ((π traj_id (trajeto_a) ∩ π traj_id (trajeto_b)) ⨝ segmento_a)))",
		referenceExpr:
			"π traj_id ((((π traj_id (trajeto_a) ∩ π traj_id (trajeto_b)) ⨝ segmento_a) − ((π traj_id (trajeto_a) ∩ π traj_id (trajeto_b)) ⨝ segmento_b)) ∪ (((π traj_id (trajeto_a) ∩ π traj_id (trajeto_b)) ⨝ segmento_b) − ((π traj_id (trajeto_a) ∩ π traj_id (trajeto_b)) ⨝ segmento_a)))",
	},
	{
		id: "ch4",
		title: "4. Safe Broad-Spectrum Antivirals (÷ + ▷)",
		preset: "antiviral",
		prompt: "Return (composto) covering ALL hemorrhagic viruses with NO severe contraindication.",
		starterExpr:
			"((π composto, virus_id (tratamento)) ÷ (π virus_id (σ hemorragico = 'sim' (virus)))) ▷ contraindicacao",
		referenceExpr:
			"((π composto, virus_id (tratamento)) ÷ (π virus_id (σ hemorragico = 'sim' (virus)))) ▷ contraindicacao",
	},
];
