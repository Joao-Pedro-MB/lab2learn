"""In-process Property Graph & Cypher subset evaluator plus Network Science algorithms."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np
from scipy import sparse


@dataclass
class PGNode:
    """Labeled property graph vertex."""

    node_id: int
    labels: set[str] = field(default_factory=set)
    props: dict[str, Any] = field(default_factory=dict)


@dataclass
class PGEdge:
    """Typed directed property graph relationship."""

    edge_id: int
    src: int
    dst: int
    rel_type: str
    props: dict[str, Any] = field(default_factory=dict)


class PropertyGraph:
    """In-memory Property Graph supporting executable Cypher subset queries."""

    def __init__(self) -> None:
        self._next_node = 1
        self._next_edge = 1
        self.nodes: dict[int, PGNode] = {}
        self.edges: dict[int, PGEdge] = {}

    def add_node(self, labels: list[str] | set[str], **props: Any) -> PGNode:
        nid = self._next_node
        self._next_node += 1
        node = PGNode(node_id=nid, labels=set(labels), props=dict(props))
        self.nodes[nid] = node
        return node

    def add_edge(self, src: int, dst: int, rel_type: str, **props: Any) -> PGEdge:
        eid = self._next_edge
        self._next_edge += 1
        edge = PGEdge(edge_id=eid, src=src, dst=dst, rel_type=rel_type, props=dict(props))
        self.edges[eid] = edge
        return edge

    def delete_edge(self, edge_id: int) -> None:
        self.edges.pop(edge_id, None)

    def delete_node(self, node_id: int, detach: bool = False) -> None:
        incident = [eid for eid, e in self.edges.items() if e.src == node_id or e.dst == node_id]
        if incident and not detach:
            raise ValueError(
                f"Cannot DELETE node {node_id} with {len(incident)} edges; use DETACH DELETE."
            )
        for eid in incident:
            del self.edges[eid]
        self.nodes.pop(node_id, None)

    def to_networkx(self) -> nx.DiGraph:
        g = nx.DiGraph()
        for nid, n in self.nodes.items():
            g.add_node(nid, labels=tuple(sorted(n.labels)), **n.props)
        for e in self.edges.values():
            g.add_edge(e.src, e.dst, rel_type=e.rel_type, **e.props)
        return g


# --- Lightweight Cypher Subset Engine ----------------------------------------


_NODE_PAT = re.compile(
    r"^\(\s*(?P<var>[A-Za-z_]\w*)?\s*(?P<labels>(?::[A-Za-z_]\w*)*)\s*(?:\{(?P<props>[^}]*)\})?\s*\)$"
)
_EDGE_PAT = re.compile(
    r"^(?P<ldir><)?-\[\s*(?P<var>[A-Za-z_]\w*)?\s*(?::(?P<types>[A-Za-z_|]\w*(?:\|[A-Za-z_]\w*)*))?"
    r"\s*(?:\*(?P<minh>\d+)?(?:\.\.(?P<maxh>\d+))?)?\s*(?:\{(?P<props>[^}]*)\})?\s*\]-(?P<rdir>>)?$"
)


def _parse_props(raw: str | None) -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    out: dict[str, Any] = {}
    for pair in raw.split(","):
        if ":" not in pair:
            continue
        k, v = pair.split(":", 1)
        key = k.strip()
        val_s = v.strip()
        if (val_s.startswith("'") and val_s.endswith("'")) or (
            val_s.startswith('"') and val_s.endswith('"')
        ):
            out[key] = val_s[1:-1]
        else:
            try:
                out[key] = float(val_s) if "." in val_s else int(val_s)
            except ValueError:
                out[key] = val_s
    return out


def _parse_node_spec(token: str) -> dict[str, Any]:
    m = _NODE_PAT.match(token.strip())
    if not m:
        raise SyntaxError(f"Invalid Cypher node pattern: {token}")
    labels = {lbl for lbl in (m.group("labels") or "").split(":") if lbl}
    return {
        "var": m.group("var"),
        "labels": labels,
        "props": _parse_props(m.group("props")),
    }


def _parse_edge_spec(token: str) -> dict[str, Any]:
    m = _EDGE_PAT.match(token.strip())
    if not m:
        raise SyntaxError(f"Invalid Cypher relationship pattern: {token}")
    ldir = bool(m.group("ldir"))
    rdir = bool(m.group("rdir"))
    direction = "out" if rdir and not ldir else ("in" if ldir and not rdir else "both")
    types = set(m.group("types").split("|")) if m.group("types") else set()
    min_h = int(m.group("minh")) if m.group("minh") else 1
    max_h = int(m.group("maxh")) if m.group("maxh") else (min_h if m.group("minh") else 1)
    return {
        "var": m.group("var"),
        "types": types,
        "direction": direction,
        "min_hops": min_h,
        "max_hops": max_h,
        "props": _parse_props(m.group("props")),
    }


def _split_chain(pattern: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split `(a:Drug)-[r:TREATS]->(p:Pathology)` into alternating node & edge specs."""
    parts = re.findall(r"\([^)]*\)|<?-\[[^\]]*\]->?", pattern.strip())
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    for idx, tok in enumerate(parts):
        if idx % 2 == 0:
            nodes.append(_parse_node_spec(tok))
        else:
            edges.append(_parse_edge_spec(tok))
    if not nodes or len(nodes) != len(edges) + 1:
        raise SyntaxError(f"Malformed Cypher pattern chain: {pattern}")
    return nodes, edges


def _node_matches(node: PGNode, spec: dict[str, Any]) -> bool:
    if not spec["labels"].issubset(node.labels):
        return False
    return all(node.props.get(k) == v for k, v in spec["props"].items())


def _match_chain(
    graph: PropertyGraph,
    pattern: str,
    existing: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    nodes_spec, edges_spec = _split_chain(pattern)
    results: list[dict[str, Any]] = []

    def _extend(
        binding: dict[str, Any],
        edge_idx: int,
        curr_node: PGNode,
    ) -> None:
        if edge_idx == len(edges_spec):
            results.append(dict(binding))
            return

        espec = edges_spec[edge_idx]
        nspec = nodes_spec[edge_idx + 1]

        # BFS/DFS for 1..max_hops variable-length traversal
        def _hop(cur_id: int, depth: int, visited_edges: set[int]) -> None:
            if depth >= espec["min_hops"]:
                target = graph.nodes[cur_id]
                if _node_matches(target, nspec):
                    var = nspec["var"]
                    if var is None or var not in binding or binding[var] is target:
                        nxt_bind = dict(binding)
                        if var:
                            nxt_bind[var] = target
                        _extend(nxt_bind, edge_idx + 1, target)
            if depth >= espec["max_hops"]:
                return
            for edge in graph.edges.values():
                if edge.edge_id in visited_edges:
                    continue
                if espec["types"] and edge.rel_type not in espec["types"]:
                    continue
                if not all(edge.props.get(k) == v for k, v in espec["props"].items()):
                    continue
                next_id: int | None = None
                if espec["direction"] in ("out", "both") and edge.src == cur_id:
                    next_id = edge.dst
                elif espec["direction"] in ("in", "both") and edge.dst == cur_id:
                    next_id = edge.src
                if next_id is None:
                    continue
                if espec["min_hops"] == 1 and espec["max_hops"] == 1 and espec["var"]:
                    binding_e = dict(binding)
                    binding_e[espec["var"]] = edge
                    target = graph.nodes[next_id]
                    if _node_matches(target, nspec):
                        nvar = nspec["var"]
                        if nvar is None or nvar not in binding_e or binding_e[nvar] is target:
                            if nvar:
                                binding_e[nvar] = target
                            _extend(binding_e, edge_idx + 1, target)
                else:
                    _hop(next_id, depth + 1, visited_edges | {edge.edge_id})

        _hop(curr_node.node_id, 0, set())

    start_spec = nodes_spec[0]
    for base in existing:
        svar = start_spec["var"]
        if svar and svar in base:
            cand_nodes = (
                [base[svar]]
                if isinstance(base[svar], PGNode) and _node_matches(base[svar], start_spec)
                else []
            )
        else:
            cand_nodes = [n for n in graph.nodes.values() if _node_matches(n, start_spec)]
        for node in cand_nodes:
            b = dict(base)
            if svar:
                b[svar] = node
            _extend(b, 0, node)
    return results


def _resolve_cypher_val(expr: str, binding: dict[str, Any]) -> Any:
    s = expr.strip()
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        return s[1:-1]
    try:
        return float(s) if "." in s else int(s)
    except ValueError:
        pass
    if "." in s:
        var, prop = s.split(".", 1)
        obj = binding.get(var.strip())
        if isinstance(obj, (PGNode, PGEdge)):
            return obj.props.get(prop.strip())
        return None
    obj = binding.get(s)
    if isinstance(obj, PGNode):
        return obj.props.get("name", obj.node_id)
    if isinstance(obj, PGEdge):
        return obj.rel_type
    return obj


def _eval_where_clause(where_str: str, binding: dict[str, Any], graph: PropertyGraph) -> bool:
    """Evaluate conjunctive/disjunctive Cypher WHERE predicates including NOT pattern checks."""
    or_parts = re.split(r"\bOR\b", where_str, flags=re.IGNORECASE)
    for or_branch in or_parts:
        and_parts = re.split(r"\bAND\b", or_branch, flags=re.IGNORECASE)
        branch_ok = True
        for atom in and_parts:
            a = atom.strip()
            if not a:
                continue
            neg = False
            if re.match(r"^NOT\b", a, flags=re.IGNORECASE):
                neg = True
                a = re.sub(r"^NOT\s+", "", a, flags=re.IGNORECASE).strip()
            # Pattern predicate: NOT (d2)-[:CAUSES]->(s)
            if a.startswith("(") and "]-" in a:
                sub = _match_chain(graph, a, [binding])
                val = len(sub) > 0
                if neg:
                    val = not val
                if not val:
                    branch_ok = False
                    break
                continue
            m_contains = re.match(r"^(.+?)\s+CONTAINS\s+(.+)$", a, flags=re.IGNORECASE)
            if m_contains:
                lv = str(_resolve_cypher_val(m_contains.group(1), binding) or "")
                rv = str(_resolve_cypher_val(m_contains.group(2), binding) or "")
                ok = rv in lv
                if neg:
                    ok = not ok
                if not ok:
                    branch_ok = False
                    break
                continue
            m_cmp = re.match(r"^(.+?)\s*(<>|!=|<=|>=|=|<|>)\s*(.+)$", a)
            if not m_cmp:
                raise SyntaxError(f"Unsupported WHERE predicate: {atom}")
            lhs = _resolve_cypher_val(m_cmp.group(1), binding)
            op = m_cmp.group(2)
            rhs = _resolve_cypher_val(m_cmp.group(3), binding)
            if op == "=":
                ok = lhs == rhs
            elif op in ("<>", "!="):
                ok = lhs != rhs
            elif lhs is None or rhs is None:
                ok = False
            elif op == "<":
                ok = lhs < rhs
            elif op == "<=":
                ok = lhs <= rhs
            elif op == ">":
                ok = lhs > rhs
            elif op == ">=":
                ok = lhs >= rhs
            else:
                ok = False
            if neg:
                ok = not ok
            if not ok:
                branch_ok = False
                break
        if branch_ok:
            return True
    return False


def execute_cypher(graph: PropertyGraph, query: str) -> list[dict[str, Any]]:
    """Execute a Cypher subset statement (CREATE, MATCH, WHERE, DELETE, RETURN, ORDER BY, LIMIT)."""
    clean = " ".join(
        line.strip() for line in query.strip().splitlines() if not line.strip().startswith("//")
    )
    clean = clean.rstrip(";").strip()
    if not clean:
        return []

    # Standalone CREATE
    if re.match(r"^CREATE\b", clean, flags=re.IGNORECASE) and not re.search(
        r"\bMATCH\b", clean, flags=re.IGNORECASE
    ):
        pat = re.sub(r"^CREATE\s+", "", clean, flags=re.IGNORECASE).strip()
        nodes_spec, edges_spec = _split_chain(pat)
        created_nodes: list[PGNode] = []
        for ns in nodes_spec:
            created_nodes.append(graph.add_node(ns["labels"], **ns["props"]))
        for idx, es in enumerate(edges_spec):
            if not es["types"]:
                raise SyntaxError("CREATE relationship requires a type, e.g. [:TREATS]")
            rtype = next(iter(es["types"]))
            if es["direction"] == "in":
                graph.add_edge(
                    created_nodes[idx + 1].node_id, created_nodes[idx].node_id, rtype, **es["props"]
                )
            else:
                graph.add_edge(
                    created_nodes[idx].node_id, created_nodes[idx + 1].node_id, rtype, **es["props"]
                )
        return [{"created_nodes": len(created_nodes), "created_edges": len(edges_spec)}]

    # Parse clause sequence: MATCH ... [WHERE ...] [CREATE ... | DELETE ... | RETURN ...]
    clause_re = re.compile(
        r"\b(MATCH|WHERE|CREATE|DETACH\s+DELETE|DELETE|RETURN|ORDER\s+BY|LIMIT)\b",
        flags=re.IGNORECASE,
    )
    tokens = clause_re.split(clean)
    clauses: list[tuple[str, str]] = []
    for i in range(1, len(tokens), 2):
        kw = re.sub(r"\s+", " ", tokens[i].upper())
        clauses.append((kw, tokens[i + 1].strip()))

    bindings: list[dict[str, Any]] = [{}]
    return_clause: str | None = None
    order_clause: str | None = None
    limit_val: int | None = None

    for kw, body in clauses:
        if kw == "MATCH":
            for sub_pat in _split_top_level_commas(body):
                bindings = _match_chain(graph, sub_pat, bindings)
        elif kw == "WHERE":
            bindings = [b for b in bindings if _eval_where_clause(body, b, graph)]
        elif kw == "CREATE":
            nodes_spec, edges_spec = _split_chain(body)
            created_e = 0
            for b in bindings:
                resolved: list[PGNode] = []
                for ns in nodes_spec:
                    v = ns["var"]
                    if v and v in b and isinstance(b[v], PGNode):
                        resolved.append(b[v])
                    else:
                        resolved.append(graph.add_node(ns["labels"], **ns["props"]))
                for idx, es in enumerate(edges_spec):
                    rtype = next(iter(es["types"]))
                    if es["direction"] == "in":
                        graph.add_edge(
                            resolved[idx + 1].node_id, resolved[idx].node_id, rtype, **es["props"]
                        )
                    else:
                        graph.add_edge(
                            resolved[idx].node_id, resolved[idx + 1].node_id, rtype, **es["props"]
                        )
                    created_e += 1
            return [{"created_edges": created_e}]
        elif kw in ("DELETE", "DETACH DELETE"):
            detach = kw == "DETACH DELETE"
            targets = [t.strip() for t in body.split(",") if t.strip()]
            deleted = 0
            for b in bindings:
                for t in targets:
                    obj = b.get(t)
                    if isinstance(obj, PGEdge) and obj.edge_id in graph.edges:
                        graph.delete_edge(obj.edge_id)
                        deleted += 1
                    elif isinstance(obj, PGNode) and obj.node_id in graph.nodes:
                        graph.delete_node(obj.node_id, detach=detach)
                        deleted += 1
            return [{"deleted": deleted}]
        elif kw == "RETURN":
            return_clause = body
        elif kw == "ORDER BY":
            order_clause = body
        elif kw == "LIMIT":
            limit_val = int(body)

    if return_clause is None:
        return []

    distinct = False
    if re.match(r"^DISTINCT\b", return_clause, flags=re.IGNORECASE):
        distinct = True
        return_clause = re.sub(r"^DISTINCT\s+", "", return_clause, flags=re.IGNORECASE).strip()

    items = [it.strip() for it in _split_top_level_commas(return_clause)]
    parsed_items: list[tuple[str, str, str | None]] = []  # (expr, alias, agg_fn)
    has_agg = False
    for it in items:
        m_as = re.match(r"^(.+?)\s+AS\s+([A-Za-z_]\w*)$", it, flags=re.IGNORECASE)
        expr_s = m_as.group(1).strip() if m_as else it
        alias = m_as.group(2).strip() if m_as else expr_s
        m_agg = re.match(
            r"^(COUNT|COLLECT)\s*\(\s*(DISTINCT\s+)?(.+?)\s*\)$", expr_s, flags=re.IGNORECASE
        )
        if m_agg:
            has_agg = True
            fn = m_agg.group(1).upper() + ("_DISTINCT" if m_agg.group(2) else "")
            parsed_items.append((m_agg.group(3).strip(), alias, fn))
        else:
            parsed_items.append((expr_s, alias, None))

    rows: list[dict[str, Any]] = []
    if has_agg:
        group_keys = [(e, a) for e, a, fn in parsed_items if fn is None]
        grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for b in bindings:
            key = tuple(_resolve_cypher_val(e, b) for e, _ in group_keys)
            grouped[key].append(b)
        for _gk, group_binds in grouped.items():
            row: dict[str, Any] = {}
            for expr_s, alias, fn in parsed_items:
                if fn is None:
                    row[alias] = _resolve_cypher_val(expr_s, group_binds[0])
                elif fn == "COUNT":
                    row[alias] = (
                        len(group_binds)
                        if expr_s == "*"
                        else sum(
                            1 for b in group_binds if _resolve_cypher_val(expr_s, b) is not None
                        )
                    )
                elif fn == "COUNT_DISTINCT":
                    vals = {_resolve_cypher_val(expr_s, b) for b in group_binds}
                    vals.discard(None)
                    row[alias] = len(vals)
                elif fn.startswith("COLLECT"):
                    vals_l = [_resolve_cypher_val(expr_s, b) for b in group_binds]
                    if fn == "COLLECT_DISTINCT":
                        vals_l = list(dict.fromkeys(vals_l))
                    row[alias] = vals_l
            rows.append(row)
    else:
        seen: set[tuple[Any, ...]] = set()
        for b in bindings:
            row = {alias: _resolve_cypher_val(expr_s, b) for expr_s, alias, _ in parsed_items}
            if distinct:
                sig = tuple(str(v) for v in row.values())
                if sig in seen:
                    continue
                seen.add(sig)
            rows.append(row)

    if order_clause:
        m_ord = re.match(r"^(.+?)(?:\s+(ASC|DESC))?$", order_clause.strip(), flags=re.IGNORECASE)
        if m_ord:
            okey = m_ord.group(1).strip()
            desc = (m_ord.group(2) or "ASC").upper() == "DESC"
            rows.sort(
                key=lambda r: (r.get(okey) is None, r.get(okey) if r.get(okey) is not None else ""),
                reverse=desc,
            )

    if limit_val is not None:
        rows = rows[:limit_val]
    return rows


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(text[start:idx].strip())
            start = idx + 1
    parts.append(text[start:].strip())
    return [p for p in parts if p]


# --- Network Science & Bipartite Projection Algorithms -----------------------


def pagerank_power_iteration(
    g: nx.DiGraph | nx.Graph,
    alpha: float = 0.85,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> dict[Any, float]:
    """Glass-box sparse PageRank handling dangling nodes, matching NetworkX to <1e-10."""
    dg = g if isinstance(g, nx.DiGraph) else g.to_directed()
    nodes = list(dg.nodes())
    n = len(nodes)
    if n == 0:
        return {}
    idx = {u: i for i, u in enumerate(nodes)}
    rows_i: list[int] = []
    cols_i: list[int] = []
    vals: list[float] = []
    dangling: list[int] = []

    for u in nodes:
        out_edges = list(dg.out_edges(u, data=True))
        total_w = sum(float(d.get("weight", 1.0)) for _, _, d in out_edges)
        if total_w <= 0.0:
            dangling.append(idx[u])
            continue
        for _, v, d in out_edges:
            rows_i.append(idx[v])
            cols_i.append(idx[u])
            vals.append(float(d.get("weight", 1.0)) / total_w)

    mat = sparse.csc_array((vals, (rows_i, cols_i)), shape=(n, n), dtype=np.float64)
    r = np.full(n, 1.0 / n, dtype=np.float64)
    dangling_arr = np.array(dangling, dtype=np.int64)

    for _ in range(max_iter):
        dangling_mass = float(r[dangling_arr].sum()) if len(dangling_arr) else 0.0
        r_next = alpha * (mat @ r) + (alpha * dangling_mass + (1.0 - alpha)) / n
        if float(np.abs(r_next - r).sum()) < tol:
            r = r_next
            break
        r = r_next
    r /= r.sum()
    return {u: float(r[i]) for i, u in enumerate(nodes)}


def project_bipartite_matrix(
    edges: list[tuple[str, str]],
    mode: str = "newman",
) -> nx.Graph:
    """Project bipartite (left_entity, right_feature) pairs onto right_feature unipartite graph.

    Modes:
      - 'raw':       B^T B co-occurrence count (prone to high-degree hub hairballs)
      - 'newman':    Newman (2001) hyperbolic collaboration weighting sum_u 1 / (k_u - 1)
      - 'jaccard':   |N(i) ∩ N(j)| / |N(i) ∪ N(j)|
      - 'cosine':    |N(i) ∩ N(j)| / sqrt(|N(i)| * |N(j)|)
    """
    left_to_rights: dict[str, set[str]] = defaultdict(set)
    right_to_lefts: dict[str, set[str]] = defaultdict(set)
    for left, right in edges:
        left_to_rights[left].add(right)
        right_to_lefts[right].add(left)

    weights: dict[tuple[str, str], float] = defaultdict(float)
    for _left, rights in left_to_rights.items():
        rlist = sorted(rights)
        deg = len(rlist)
        if deg < 2:
            continue
        inc = 1.0 / (deg - 1) if mode == "newman" else 1.0
        for i in range(deg):
            for j in range(i + 1, deg):
                weights[(rlist[i], rlist[j])] += inc

    g = nx.Graph()
    for rnode in right_to_lefts:
        g.add_node(rnode, left_degree=len(right_to_lefts[rnode]))

    for (u, v), raw_w in weights.items():
        if mode == "jaccard":
            nu, nv = right_to_lefts[u], right_to_lefts[v]
            w = len(nu & nv) / len(nu | nv)
        elif mode == "cosine":
            nu, nv = right_to_lefts[u], right_to_lefts[v]
            w = len(nu & nv) / float(np.sqrt(len(nu) * len(nv)))
        else:
            w = raw_w
        if w > 0:
            g.add_edge(u, v, weight=float(w))
    return g


def detect_communities_louvain(
    g: nx.Graph,
    seed: int = 42,
) -> tuple[list[set[Any]], float]:
    """Run Louvain community detection and return (communities, modularity Q)."""
    comms = list(nx.community.louvain_communities(g, weight="weight", seed=seed))
    q = float(nx.community.modularity(g, comms, weight="weight"))
    return comms, q


def configuration_null_modularity_zscore(
    g: nx.Graph,
    n_null: int = 12,
    seed: int = 42,
) -> dict[str, float]:
    """Compare observed modularity Q against Maslov-Sneppen degree-preserving null graphs."""
    _, q_obs = detect_communities_louvain(g, seed=seed)
    rng = np.random.default_rng(seed)
    null_qs: list[float] = []
    nswap = max(10, min(g.number_of_edges() * 2, 1500))
    for i in range(n_null):
        rewired = g.copy()
        nx.double_edge_swap(
            rewired,
            nswap=nswap,
            max_tries=nswap * 10,
            seed=int(rng.integers(0, 100_000)),
        )
        _, q_rand = detect_communities_louvain(rewired, seed=seed + i + 1)
        null_qs.append(q_rand)
    mean_q = float(np.mean(null_qs))
    std_q = float(np.std(null_qs, ddof=1)) if len(null_qs) > 1 else 0.0
    z = (q_obs - mean_q) / std_q if std_q > 1e-12 else 0.0
    return {
        "q_observed": q_obs,
        "q_null_mean": mean_q,
        "q_null_std": std_q,
        "z_score": float(z),
    }
