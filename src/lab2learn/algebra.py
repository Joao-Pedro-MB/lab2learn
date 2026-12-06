"""Glass-box Executable Relational Algebra parser, AST evaluator, and SQL compiler.

Supports Unicode and ASCII operators:
  - Selection:    σ cond (E)    | sigma[cond](E) | select[cond](E)
  - Projection:   π a, b (E)    | pi[a, b](E)    | project[a, b](E)
  - Rename:       ρ New (E)     | ρ a->x, b->y (E) | rho[...](E)
  - Set ops:      ∪ (union), ∩ (intersect), − / - (diff)
  - Joins:        ⨯ (cross), ⨝ (natural join), ⨝[cond] (theta join),
                  ⋉ (semijoin), ▷ (antijoin)
  - Division:     ÷ (div) — exact universal quantification R ÷ S
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from lab2learn.datasets import find_data_dir, read_csv_rows

Scalar = int | float | str | bool | None


@dataclass(frozen=True)
class Relation:
    """Immutable set-semantics relation (schema + deduplicated tuple set)."""

    name: str
    columns: tuple[str, ...]
    rows: frozenset[tuple[Scalar, ...]]

    @classmethod
    def from_rows(
        cls,
        name: str,
        columns: Iterable[str],
        rows: Iterable[Iterable[Scalar]],
    ) -> Relation:
        cols = tuple(columns)
        norm_rows: set[tuple[Scalar, ...]] = set()
        for r in rows:
            tup = tuple(r)
            if len(tup) != len(cols):
                raise ValueError(
                    f"Relation '{name}' row width {len(tup)} != schema width {len(cols)} ({cols})"
                )
            norm_rows.add(tup)
        return cls(name=name, columns=cols, rows=frozenset(norm_rows))

    def __len__(self) -> int:
        return len(self.rows)

    def sorted_rows(self) -> list[tuple[Scalar, ...]]:
        return sorted(self.rows, key=lambda r: tuple("" if v is None else str(v) for v in r))

    def to_dicts(self) -> list[dict[str, Scalar]]:
        return [dict(zip(self.columns, row, strict=True)) for row in self.sorted_rows()]

    def format_table(self, max_rows: int = 20) -> str:
        """Render a crisp ASCII table of the relation."""
        rows = self.sorted_rows()
        shown = rows[:max_rows]
        widths = [len(c) for c in self.columns]
        for row in shown:
            for i, v in enumerate(row):
                widths[i] = max(widths[i], len("NULL" if v is None else str(v)))
        sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
        hdr = (
            "| " + " | ".join(c.ljust(w) for c, w in zip(self.columns, widths, strict=True)) + " |"
        )
        lines = [sep, hdr, sep]
        for row in shown:
            vals = [
                ("NULL" if v is None else str(v)).ljust(w) for v, w in zip(row, widths, strict=True)
            ]
            lines.append("| " + " | ".join(vals) + " |")
        lines.append(sep)
        if len(rows) > max_rows:
            lines.append(f"... ({len(rows) - max_rows} more rows, total {len(rows)})")
        return "\n".join(lines)

    def equivalent_to(self, other: Relation) -> bool:
        """Check set-equality of columns (order-aware) and tuple sets."""
        return self.columns == other.columns and self.rows == other.rows


@dataclass(frozen=True)
class PlanTrace:
    """Execution tree node capturing operator label, output cardinality, and children."""

    operator: str
    detail: str
    row_count: int
    columns: tuple[str, ...]
    children: tuple[PlanTrace, ...] = ()

    def format_tree(self, indent: int = 0) -> str:
        pad = "  " * indent
        line = f"{pad}{self.operator} [{self.detail}] -> {self.row_count} rows {list(self.columns)}"
        parts = [line]
        for child in self.children:
            parts.append(child.format_tree(indent + 1))
        return "\n".join(parts)

    def total_intermediate_rows(self) -> int:
        return self.row_count + sum(c.total_intermediate_rows() for c in self.children)


# --- AST Definitions ---------------------------------------------------------


class RAExpr:
    """Base AST node for Relational Algebra expressions."""


@dataclass(frozen=True)
class RelRef(RAExpr):
    name: str


@dataclass(frozen=True)
class Select(RAExpr):
    predicate: Pred
    child: RAExpr


@dataclass(frozen=True)
class Project(RAExpr):
    columns: tuple[str, ...]
    child: RAExpr


@dataclass(frozen=True)
class Rename(RAExpr):
    new_name: str | None
    col_map: tuple[tuple[str, str], ...]
    child: RAExpr


@dataclass(frozen=True)
class BinaryOp(RAExpr):
    op: str  # union, intersect, diff, cross, join, semijoin, antijoin, div
    left: RAExpr
    right: RAExpr
    predicate: Pred | None = None


class Pred:
    """Base boolean predicate AST node."""


@dataclass(frozen=True)
class ComparePred(Pred):
    left: ValueExpr
    op: str  # =, !=, <, <=, >, >=
    right: ValueExpr


@dataclass(frozen=True)
class LogicPred(Pred):
    op: str  # AND, OR
    left: Pred
    right: Pred


@dataclass(frozen=True)
class NotPred(Pred):
    inner: Pred


@dataclass(frozen=True)
class ValueExpr:
    kind: str  # "col", "num", "str", "null"
    value: Any


# --- Lexer & Parser ----------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str


_UNICODE_MAP = {
    "σ": "SIGMA",
    "π": "PI",
    "ρ": "RHO",
    "∪": "UNION",
    "∩": "INTERSECT",
    "−": "DIFF",
    "⨯": "CROSS",
    "×": "CROSS",
    "⨝": "JOIN",
    "⋉": "SEMIJOIN",
    "▷": "ANTIJOIN",
    "÷": "DIV",
}

_KEYWORDS = {
    "sigma": "SIGMA",
    "select": "SIGMA",
    "pi": "PI",
    "project": "PI",
    "rho": "RHO",
    "rename": "RHO",
    "union": "UNION",
    "intersect": "INTERSECT",
    "diff": "DIFF",
    "minus": "DIFF",
    "cross": "CROSS",
    "join": "JOIN",
    "semijoin": "SEMIJOIN",
    "antijoin": "ANTIJOIN",
    "div": "DIV",
    "and": "AND",
    "or": "OR",
    "not": "NOT",
    "null": "NULL",
}


def _tokenize(src: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if ch in _UNICODE_MAP:
            tokens.append(_Token(_UNICODE_MAP[ch], ch))
            i += 1
            continue
        if src[i : i + 2] in ("<=", ">=", "!=", "<>", "->"):
            op = src[i : i + 2]
            kind = "ARROW" if op == "->" else "CMP"
            tokens.append(_Token(kind, "!=" if op == "<>" else op))
            i += 2
            continue
        if ch in ("=", "<", ">"):
            tokens.append(_Token("CMP", ch))
            i += 1
            continue
        if ch == "-":
            tokens.append(_Token("DIFF", "-"))
            i += 1
            continue
        if ch in ("(", ")", "[", "]", ","):
            tokens.append(_Token(ch, ch))
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            buf: list[str] = []
            while i < n and src[i] != quote:
                buf.append(src[i])
                i += 1
            if i >= n:
                raise SyntaxError("Unterminated string literal in Relational Algebra expression")
            i += 1
            tokens.append(_Token("STR", "".join(buf)))
            continue
        if ch.isdigit():
            start = i
            while i < n and (src[i].isdigit() or src[i] == "."):
                i += 1
            tokens.append(_Token("NUM", src[start:i]))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (src[i].isalnum() or ch == "_" or src[i] in ("_", ".")):
                i += 1
            word = src[start:i]
            lower = word.lower()
            if lower in _KEYWORDS and "." not in word:
                tokens.append(_Token(_KEYWORDS[lower], word))
            else:
                tokens.append(_Token("IDENT", word))
            continue
        raise SyntaxError(f"Unexpected character '{ch}' at position {i} in: {src}")
    tokens.append(_Token("EOF", ""))
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> _Token:
        return self.tokens[self.pos]

    def consume(self, expected: str | None = None) -> _Token:
        tok = self.tokens[self.pos]
        if expected is not None and tok.kind != expected:
            raise SyntaxError(f"Expected {expected}, got {tok.kind} ('{tok.text}')")
        self.pos += 1
        return tok

    def parse(self) -> RAExpr:
        expr = self.parse_set()
        if self.peek().kind != "EOF":
            raise SyntaxError(f"Unexpected trailing token '{self.peek().text}'")
        return expr

    def parse_set(self) -> RAExpr:
        left = self.parse_join()
        while self.peek().kind in ("UNION", "INTERSECT", "DIFF"):
            op_tok = self.consume()
            right = self.parse_join()
            left = BinaryOp(op=op_tok.kind.lower(), left=left, right=right)
        return left

    def parse_join(self) -> RAExpr:
        left = self.parse_unary()
        while self.peek().kind in ("CROSS", "JOIN", "SEMIJOIN", "ANTIJOIN", "DIV"):
            op_tok = self.consume()
            pred: Pred | None = None
            if op_tok.kind == "JOIN" and self.peek().kind == "[":
                self.consume("[")
                pred = self.parse_pred()
                self.consume("]")
            right = self.parse_unary()
            left = BinaryOp(op=op_tok.kind.lower(), left=left, right=right, predicate=pred)
        return left

    def parse_unary(self) -> RAExpr:
        kind = self.peek().kind
        if kind == "SIGMA":
            self.consume("SIGMA")
            if self.peek().kind == "[":
                self.consume("[")
                pred = self.parse_pred()
                self.consume("]")
            else:
                pred = self.parse_pred()
            self.consume("(")
            child = self.parse_set()
            self.consume(")")
            return Select(predicate=pred, child=child)
        if kind == "PI":
            self.consume("PI")
            bracketed = self.peek().kind == "["
            if bracketed:
                self.consume("[")
            cols = [self.consume("IDENT").text]
            while self.peek().kind == ",":
                self.consume(",")
                cols.append(self.consume("IDENT").text)
            if bracketed:
                self.consume("]")
            self.consume("(")
            child = self.parse_set()
            self.consume(")")
            return Project(columns=tuple(cols), child=child)
        if kind == "RHO":
            self.consume("RHO")
            bracketed = self.peek().kind == "["
            if bracketed:
                self.consume("[")
            new_name: str | None = None
            col_map: list[tuple[str, str]] = []
            # Support ρ NewName (E) | ρ a->b, c->d (E) | ρ NewName[a->b] (E)
            first = self.consume("IDENT").text
            if self.peek().kind == "ARROW":
                self.consume("ARROW")
                col_map.append((first, self.consume("IDENT").text))
                while self.peek().kind == ",":
                    self.consume(",")
                    src_col = self.consume("IDENT").text
                    self.consume("ARROW")
                    dst_col = self.consume("IDENT").text
                    col_map.append((src_col, dst_col))
            else:
                new_name = first
                if self.peek().kind == "[" and not bracketed:
                    self.consume("[")
                    src_col = self.consume("IDENT").text
                    self.consume("ARROW")
                    col_map.append((src_col, self.consume("IDENT").text))
                    while self.peek().kind == ",":
                        self.consume(",")
                        src_col = self.consume("IDENT").text
                        self.consume("ARROW")
                        col_map.append((src_col, self.consume("IDENT").text))
                    self.consume("]")
            if bracketed:
                self.consume("]")
            self.consume("(")
            child = self.parse_set()
            self.consume(")")
            return Rename(new_name=new_name, col_map=tuple(col_map), child=child)
        if kind == "(":
            self.consume("(")
            inner = self.parse_set()
            self.consume(")")
            return inner
        if kind == "IDENT":
            return RelRef(self.consume("IDENT").text)
        raise SyntaxError(f"Unexpected token {kind} ('{self.peek().text}')")

    def parse_pred(self) -> Pred:
        return self.parse_or()

    def parse_or(self) -> Pred:
        left = self.parse_and()
        while self.peek().kind == "OR":
            self.consume("OR")
            right = self.parse_and()
            left = LogicPred("OR", left, right)
        return left

    def parse_and(self) -> Pred:
        left = self.parse_not()
        while self.peek().kind == "AND":
            self.consume("AND")
            right = self.parse_not()
            left = LogicPred("AND", left, right)
        return left

    def parse_not(self) -> Pred:
        if self.peek().kind == "NOT":
            self.consume("NOT")
            return NotPred(self.parse_not())
        if self.peek().kind == "(":
            # Lookahead: predicate grouping inside sigma[...]
            saved = self.pos
            try:
                self.consume("(")
                inner = self.parse_or()
                self.consume(")")
                return inner
            except SyntaxError:
                self.pos = saved
        left = self.parse_val()
        op = self.consume("CMP").text
        right = self.parse_val()
        return ComparePred(left, op, right)

    def parse_val(self) -> ValueExpr:
        tok = self.peek()
        if tok.kind == "IDENT":
            self.consume("IDENT")
            return ValueExpr("col", tok.text)
        if tok.kind == "STR":
            self.consume("STR")
            return ValueExpr("str", tok.text)
        if tok.kind == "NUM":
            self.consume("NUM")
            num = float(tok.text) if "." in tok.text else int(tok.text)
            return ValueExpr("num", num)
        if tok.kind == "NULL":
            self.consume("NULL")
            return ValueExpr("null", None)
        raise SyntaxError(f"Expected value in predicate, got {tok.kind} ('{tok.text}')")


def parse_ra(expr: str) -> RAExpr:
    """Parse a Unicode or ASCII Relational Algebra expression into an AST."""
    return _Parser(_tokenize(expr)).parse()


# --- Evaluator ---------------------------------------------------------------


def _resolve_col(col_name: str, row_map: Mapping[str, Scalar]) -> Scalar:
    if col_name in row_map:
        return row_map[col_name]
    short = col_name.split(".")[-1]
    matches = [v for k, v in row_map.items() if k == short or k.endswith(f".{short}")]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise KeyError(f"Ambiguous column '{col_name}' in {list(row_map.keys())}")
    raise KeyError(f"Unknown column '{col_name}' in {list(row_map.keys())}")


def _eval_value(ve: ValueExpr, row_map: Mapping[str, Scalar]) -> Scalar:
    if ve.kind == "col":
        return _resolve_col(str(ve.value), row_map)
    return ve.value


def _eval_pred(pred: Pred, row_map: Mapping[str, Scalar]) -> bool:
    if isinstance(pred, LogicPred):
        if pred.op == "AND":
            return _eval_pred(pred.left, row_map) and _eval_pred(pred.right, row_map)
        return _eval_pred(pred.left, row_map) or _eval_pred(pred.right, row_map)
    if isinstance(pred, NotPred):
        return not _eval_pred(pred.inner, row_map)
    if isinstance(pred, ComparePred):
        lv = _eval_value(pred.left, row_map)
        rv = _eval_value(pred.right, row_map)
        if pred.left.kind == "null" or pred.right.kind == "null":
            return (lv is None) == (rv is None) if pred.op == "=" else (lv is None) != (rv is None)
        if lv is None or rv is None:
            return False
        if pred.op == "=":
            return lv == rv
        if pred.op == "!=":
            return lv != rv
        if isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
            if pred.op == "<":
                return lv < rv
            if pred.op == "<=":
                return lv <= rv
            if pred.op == ">":
                return lv > rv
            if pred.op == ">=":
                return lv >= rv
        if isinstance(lv, str) and isinstance(rv, str):
            if pred.op == "<":
                return lv < rv
            if pred.op == "<=":
                return lv <= rv
            if pred.op == ">":
                return lv > rv
            if pred.op == ">=":
                return lv >= rv
        return False
    raise ValueError(f"Unsupported predicate node: {pred}")


def _pred_to_str(pred: Pred) -> str:
    if isinstance(pred, LogicPred):
        return f"({_pred_to_str(pred.left)} {pred.op} {_pred_to_str(pred.right)})"
    if isinstance(pred, NotPred):
        return f"NOT ({_pred_to_str(pred.inner)})"
    if isinstance(pred, ComparePred):

        def _v(ve: ValueExpr) -> str:
            if ve.kind == "str":
                return f"'{ve.value}'"
            if ve.kind == "null":
                return "NULL"
            return str(ve.value)

        return f"{_v(pred.left)} {pred.op} {_v(pred.right)}"
    raise ValueError(f"Unsupported predicate: {pred}")


def evaluate_ra(
    expr: str | RAExpr,
    env: Mapping[str, Relation],
) -> tuple[Relation, PlanTrace]:
    """Evaluate a Relational Algebra expression and return (Relation, PlanTrace)."""
    ast = parse_ra(expr) if isinstance(expr, str) else expr
    return _eval_ast(ast, env)


def _eval_ast(node: RAExpr, env: Mapping[str, Relation]) -> tuple[Relation, PlanTrace]:
    if isinstance(node, RelRef):
        if node.name not in env:
            raise KeyError(f"Unknown relation '{node.name}'. Available: {sorted(env.keys())}")
        rel = env[node.name]
        return rel, PlanTrace("Scan", node.name, len(rel), rel.columns)

    if isinstance(node, Select):
        child_rel, child_trace = _eval_ast(node.child, env)
        kept = [
            row
            for row in child_rel.rows
            if _eval_pred(node.predicate, dict(zip(child_rel.columns, row, strict=True)))
        ]
        res = Relation.from_rows(child_rel.name, child_rel.columns, kept)
        return res, PlanTrace(
            "σ Select", _pred_to_str(node.predicate), len(res), res.columns, (child_trace,)
        )

    if isinstance(node, Project):
        child_rel, child_trace = _eval_ast(node.child, env)
        col_indices: list[int] = []
        out_cols: list[str] = []
        for col in node.columns:
            if col in child_rel.columns:
                idx = child_rel.columns.index(col)
                col_indices.append(idx)
                out_cols.append(col)
            else:
                short = col.split(".")[-1]
                matches = [
                    i
                    for i, c in enumerate(child_rel.columns)
                    if c == short or c.endswith(f".{short}")
                ]
                if len(matches) != 1:
                    raise KeyError(
                        f"Cannot resolve projected column '{col}' in {child_rel.columns}"
                    )
                col_indices.append(matches[0])
                out_cols.append(short)
        projected = [tuple(row[i] for i in col_indices) for row in child_rel.rows]
        res = Relation.from_rows(child_rel.name, out_cols, projected)
        return res, PlanTrace(
            "π Project", ", ".join(out_cols), len(res), res.columns, (child_trace,)
        )

    if isinstance(node, Rename):
        child_rel, child_trace = _eval_ast(node.child, env)
        cmap = dict(node.col_map)
        new_cols = tuple(cmap.get(c, c) for c in child_rel.columns)
        new_name = node.new_name or child_rel.name
        res = Relation(name=new_name, columns=new_cols, rows=child_rel.rows)
        detail = new_name + (
            f" ({', '.join(f'{a}->{b}' for a, b in node.col_map)})" if node.col_map else ""
        )
        return res, PlanTrace("ρ Rename", detail, len(res), res.columns, (child_trace,))

    if isinstance(node, BinaryOp):
        lrel, ltrace = _eval_ast(node.left, env)
        rrel, rtrace = _eval_ast(node.right, env)
        return _eval_binary(node.op, lrel, rrel, ltrace, rtrace, node.predicate)

    raise ValueError(f"Unsupported AST node: {node}")


def _eval_binary(
    op: str,
    lrel: Relation,
    rrel: Relation,
    ltrace: PlanTrace,
    rtrace: PlanTrace,
    predicate: Pred | None,
) -> tuple[Relation, PlanTrace]:
    if op in ("union", "intersect", "diff"):
        if len(lrel.columns) != len(rrel.columns):
            raise ValueError(
                f"Set operation '{op}' requires union-compatible schemas: "
                f"{lrel.columns} vs {rrel.columns}"
            )
        if op == "union":
            rows = lrel.rows | rrel.rows
            label = "∪ Union"
        elif op == "intersect":
            rows = lrel.rows & rrel.rows
            label = "∩ Intersect"
        else:
            rows = lrel.rows - rrel.rows
            label = "− Difference"
        res = Relation(name=lrel.name, columns=lrel.columns, rows=rows)
        return res, PlanTrace(
            label, f"{lrel.name}, {rrel.name}", len(res), res.columns, (ltrace, rtrace)
        )

    if op == "cross":
        lcols = [f"{lrel.name}.{c}" if c in rrel.columns else c for c in lrel.columns]
        rcols = [f"{rrel.name}.{c}" if c in lrel.columns else c for c in rrel.columns]
        cols = tuple(lcols + rcols)
        rows = frozenset(lr + rr for lr in lrel.rows for rr in rrel.rows)
        res = Relation(name=f"{lrel.name}_x_{rrel.name}", columns=cols, rows=rows)
        return res, PlanTrace(
            "⨯ Cross", f"{lrel.name} × {rrel.name}", len(res), cols, (ltrace, rtrace)
        )

    if op == "join":
        if predicate is not None:
            lcols = [f"{lrel.name}.{c}" if c in rrel.columns else c for c in lrel.columns]
            rcols = [f"{rrel.name}.{c}" if c in lrel.columns else c for c in rrel.columns]
            cols = tuple(lcols + rcols)
            kept: set[tuple[Scalar, ...]] = set()
            for lr in lrel.rows:
                for rr in rrel.rows:
                    combined = lr + rr
                    rmap = dict(zip(cols, combined, strict=True))
                    # Also expose qualified names for theta-join predicates
                    for c, v in zip(lrel.columns, lr, strict=True):
                        rmap[f"{lrel.name}.{c}"] = v
                    for c, v in zip(rrel.columns, rr, strict=True):
                        rmap[f"{rrel.name}.{c}"] = v
                    if _eval_pred(predicate, rmap):
                        kept.add(combined)
            res = Relation(name=f"{lrel.name}_join_{rrel.name}", columns=cols, rows=frozenset(kept))
            return res, PlanTrace(
                "⨝ ThetaJoin", _pred_to_str(predicate), len(res), cols, (ltrace, rtrace)
            )
        # Natural join
        shared = [c for c in lrel.columns if c in rrel.columns]
        l_idx = [lrel.columns.index(c) for c in shared]
        r_idx = [rrel.columns.index(c) for c in shared]
        r_keep = [i for i, c in enumerate(rrel.columns) if c not in shared]
        cols = lrel.columns + tuple(rrel.columns[i] for i in r_keep)
        kept_nat: set[tuple[Scalar, ...]] = set()
        for lr in lrel.rows:
            lkey = tuple(lr[i] for i in l_idx)
            if any(v is None for v in lkey):
                continue
            for rr in rrel.rows:
                rkey = tuple(rr[i] for i in r_idx)
                if lkey == rkey:
                    kept_nat.add(lr + tuple(rr[i] for i in r_keep))
        res = Relation(name=f"{lrel.name}_nat_{rrel.name}", columns=cols, rows=frozenset(kept_nat))
        return res, PlanTrace(
            "⨝ NaturalJoin", ", ".join(shared) or "cross", len(res), cols, (ltrace, rtrace)
        )

    if op in ("semijoin", "antijoin"):
        shared = [c for c in lrel.columns if c in rrel.columns]
        if not shared:
            raise ValueError(f"Operator '{op}' requires at least one shared column")
        l_idx = [lrel.columns.index(c) for c in shared]
        r_idx = [rrel.columns.index(c) for c in shared]
        r_keys = {tuple(rr[i] for i in r_idx) for rr in rrel.rows}
        if op == "semijoin":
            rows_sa = frozenset(lr for lr in lrel.rows if tuple(lr[i] for i in l_idx) in r_keys)
            label = "⋉ SemiJoin"
        else:
            rows_sa = frozenset(lr for lr in lrel.rows if tuple(lr[i] for i in l_idx) not in r_keys)
            label = "▷ AntiJoin"
        res = Relation(name=lrel.name, columns=lrel.columns, rows=rows_sa)
        return res, PlanTrace(label, ", ".join(shared), len(res), res.columns, (ltrace, rtrace))

    if op == "div":
        # Exact Relational Division R(X, Y) ÷ S(Y) = π_X(R) - π_X((π_X(R) × S) - R)
        y_cols = list(rrel.columns)
        missing = [c for c in y_cols if c not in lrel.columns]
        if missing:
            raise ValueError(
                f"Division R ÷ S requires S columns {y_cols} "
                f"to be a subset of R columns {lrel.columns}"
            )
        x_cols = tuple(c for c in lrel.columns if c not in y_cols)
        if not x_cols:
            raise ValueError("Division R ÷ S requires R to have at least one non-divisor column X")
        x_idx = [lrel.columns.index(c) for c in x_cols]
        y_idx = [lrel.columns.index(c) for c in y_cols]
        s_tuples = rrel.rows
        if not s_tuples:
            # Vacuously all X in R satisfy empty divisor
            all_x = frozenset(tuple(r[i] for i in x_idx) for r in lrel.rows)
            res = Relation(name=f"{lrel.name}_div_{rrel.name}", columns=x_cols, rows=all_x)
            return res, PlanTrace(
                "÷ Division", f"on {', '.join(y_cols)}", len(res), x_cols, (ltrace, rtrace)
            )

        x_to_ys: dict[tuple[Scalar, ...], set[tuple[Scalar, ...]]] = {}
        for row in lrel.rows:
            xk = tuple(row[i] for i in x_idx)
            yk = tuple(row[i] for i in y_idx)
            x_to_ys.setdefault(xk, set()).add(yk)
        winners = frozenset(xk for xk, ys in x_to_ys.items() if s_tuples.issubset(ys))
        res = Relation(name=f"{lrel.name}_div_{rrel.name}", columns=x_cols, rows=winners)
        return res, PlanTrace(
            "÷ Division", f"∀ ({', '.join(y_cols)})", len(res), x_cols, (ltrace, rtrace)
        )

    raise ValueError(f"Unsupported binary operator: {op}")


# --- Algebraic Equivalence & SQL Compiler ------------------------------------


def check_equivalence(
    expr_a: str | RAExpr,
    expr_b: str | RAExpr,
    env: Mapping[str, Relation],
) -> tuple[bool, Relation, Relation]:
    """Evaluate two Relational Algebra expressions on `env` and verify set-equivalence."""
    rel_a, _ = evaluate_ra(expr_a, env)
    rel_b, _ = evaluate_ra(expr_b, env)
    return rel_a.equivalent_to(rel_b), rel_a, rel_b


def compile_to_sql(expr: str | RAExpr, env: Mapping[str, Relation] | None = None) -> str:
    """Compile a Relational Algebra AST into executable ANSI/DuckDB SQL."""
    ast = parse_ra(expr) if isinstance(expr, str) else expr
    counter = [0]

    def _alias() -> str:
        counter[0] += 1
        return f"q{counter[0]}"

    def _pred_sql(pred: Pred) -> str:
        if isinstance(pred, LogicPred):
            return f"({_pred_sql(pred.left)} {pred.op} {_pred_sql(pred.right)})"
        if isinstance(pred, NotPred):
            return f"NOT ({_pred_sql(pred.inner)})"
        if isinstance(pred, ComparePred):

            def _val(ve: ValueExpr) -> str:
                if ve.kind == "str":
                    escaped = str(ve.value).replace("'", "''")
                    return f"'{escaped}'"
                if ve.kind == "null":
                    return "NULL"
                return str(ve.value)

            if pred.right.kind == "null":
                return f"{_val(pred.left)} {'IS NULL' if pred.op == '=' else 'IS NOT NULL'}"
            return f"{_val(pred.left)} {pred.op} {_val(pred.right)}"
        raise ValueError(pred)

    def _compile(node: RAExpr) -> str:
        if isinstance(node, RelRef):
            return f"SELECT DISTINCT * FROM {node.name}"
        if isinstance(node, Select):
            sub = _compile(node.child)
            return f"SELECT DISTINCT * FROM ({sub}) AS {_alias()} WHERE {_pred_sql(node.predicate)}"
        if isinstance(node, Project):
            sub = _compile(node.child)
            cols = ", ".join(c.split(".")[-1] for c in node.columns)
            return f"SELECT DISTINCT {cols} FROM ({sub}) AS {_alias()}"
        if isinstance(node, Rename):
            sub = _compile(node.child)
            a = node.new_name or _alias()
            if not node.col_map:
                return f"SELECT DISTINCT * FROM ({sub}) AS {a}"
            # Inspect schema if env available, otherwise project renamed cols
            if env is not None:
                child_rel, _ = _eval_ast(node.child, env)
                cmap = dict(node.col_map)
                sel = ", ".join(f"{c} AS {cmap[c]}" if c in cmap else c for c in child_rel.columns)
                return f"SELECT DISTINCT {sel} FROM ({sub}) AS {a}"
            sel = ", ".join(f"{old} AS {new}" for old, new in node.col_map)
            return f"SELECT DISTINCT {sel} FROM ({sub}) AS {a}"
        if isinstance(node, BinaryOp):
            lsql = _compile(node.left)
            rsql = _compile(node.right)
            if node.op == "union":
                return f"({lsql}) UNION ({rsql})"
            if node.op == "intersect":
                return f"({lsql}) INTERSECT ({rsql})"
            if node.op == "diff":
                return f"({lsql}) EXCEPT ({rsql})"
            if node.op == "cross":
                return (
                    f"SELECT DISTINCT * FROM ({lsql}) AS {_alias()} "
                    f"CROSS JOIN ({rsql}) AS {_alias()}"
                )
            if node.op == "join":
                if node.predicate is None:
                    return (
                        f"SELECT DISTINCT * FROM ({lsql}) AS {_alias()} "
                        f"NATURAL JOIN ({rsql}) AS {_alias()}"
                    )
                la, ra = _alias(), _alias()
                return (
                    f"SELECT DISTINCT * FROM ({lsql}) AS {la} "
                    f"JOIN ({rsql}) AS {ra} ON {_pred_sql(node.predicate)}"
                )
            if node.op in ("semijoin", "antijoin"):
                kw = "SEMI JOIN" if node.op == "semijoin" else "ANTI JOIN"
                return (
                    f"SELECT DISTINCT * FROM ({lsql}) AS {_alias()} "
                    f"NATURAL {kw} ({rsql}) AS {_alias()}"
                )
            if node.op == "div":
                if env is None:
                    raise ValueError(
                        "Compiling Relational Division (÷) to SQL requires `env` for schema cols."
                    )
                lrel, _ = _eval_ast(node.left, env)
                rrel, _ = _eval_ast(node.right, env)
                y_cols = list(rrel.columns)
                x_cols = [c for c in lrel.columns if c not in y_cols]
                x_list = ", ".join(f"r1.{c}" for c in x_cols)
                x_match = " AND ".join(f"r2.{c} = r1.{c}" for c in x_cols)
                y_match = " AND ".join(f"r2.{c} = s.{c}" for c in y_cols)
                return (
                    f"SELECT DISTINCT {x_list} FROM ({lsql}) AS r1 "
                    f"WHERE NOT EXISTS ("
                    f"SELECT 1 FROM ({rsql}) AS s WHERE NOT EXISTS ("
                    f"SELECT 1 FROM ({lsql}) AS r2 WHERE {x_match} AND {y_match}))"
                )
        raise ValueError(f"Cannot compile AST node: {node}")

    return _compile(ast)


# --- Ready-to-Use Curated Environments ---------------------------------------


def load_taxi_relations(data_dir: str | None = None) -> dict[str, Relation]:
    """Load the Taxi ISA hierarchy & ride tables as Relational Algebra Relations."""
    mob = find_data_dir(data_dir) / "mobility" / "taxi"
    env: dict[str, Relation] = {}
    for name in ("cliente", "cliente_particular", "cliente_empresa", "taxi", "corrida"):
        cols, rows = read_csv_rows(mob / f"{name}.csv")
        env[name] = Relation.from_rows(name, cols, rows)
    return env


def load_estradas_relations(data_dir: str | None = None) -> dict[str, Relation]:
    """Load the multi-agency Estradas (ARTESP vs. DNIT) routes as Relations."""
    mob = find_data_dir(data_dir) / "mobility" / "estradas"
    env: dict[str, Relation] = {}
    for name in ("cidade", "estrada", "trajeto_a", "segmento_a", "trajeto_b", "segmento_b"):
        cols, rows = read_csv_rows(mob / f"{name}.csv")
        env[name] = Relation.from_rows(name, cols, rows)
    return env


def load_antiviral_relations() -> dict[str, Relation]:
    """Epidemiology Virus–Antiviral schema for Relational Division & Set-Projection traps."""
    virus = Relation.from_rows(
        "virus",
        ("virus_id", "nome_popular", "familia", "hemorragico"),
        [
            ("V1", "Ebola", "Filoviridae", "sim"),
            ("V2", "Marburg", "Filoviridae", "sim"),
            ("V3", "Dengue Grave", "Flaviviridae", "sim"),
            ("V4", "Influenza A", "Orthomyxoviridae", "nao"),
            ("V5", "SARS-CoV-2", "Coronaviridae", "nao"),
        ],
    )
    tratamento = Relation.from_rows(
        "tratamento",
        ("composto", "virus_id", "eficacia_pct"),
        [
            ("Remdesivir", "V1", 84),
            ("Remdesivir", "V2", 79),
            ("Remdesivir", "V3", 62),
            ("Remdesivir", "V5", 81),
            ("Favipiravir", "V1", 72),
            ("Favipiravir", "V2", 70),
            ("Favipiravir", "V4", 86),
            ("Ribavirina", "V1", 58),
            ("Ribavirina", "V2", 55),
            ("Ribavirina", "V3", 61),
            ("Oseltamivir", "V4", 91),
        ],
    )
    contraindicacao = Relation.from_rows(
        "contraindicacao",
        ("composto", "risco_severo"),
        [
            ("Ribavirina", "Teratogenicidade"),
            ("Favipiravir", "Hepatotoxicidade"),
        ],
    )
    return {
        "virus": virus,
        "tratamento": tratamento,
        "contraindicacao": contraindicacao,
    }
