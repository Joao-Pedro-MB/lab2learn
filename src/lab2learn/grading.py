"""Deterministic self-grading harness for interactive notebook exercises."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from lab2learn.algebra import Relation


@dataclass(frozen=True)
class ExerciseResult:
    """Structured outcome of a notebook self-check."""

    exercise_id: str
    passed: bool
    message: str


def _emit(res: ExerciseResult) -> ExerciseResult:
    tag = "PASS" if res.passed else "FAIL"
    print(f"[{tag}] {res.exercise_id}: {res.message}")
    if not res.passed:
        raise AssertionError(f"{res.exercise_id} failed: {res.message}")
    return res


def check_relation(
    exercise_id: str,
    actual: Relation,
    expected_columns: Iterable[str],
    expected_rows: Iterable[tuple[Any, ...]],
) -> ExerciseResult:
    """Verify exact schema and set-equality of a Relational Algebra Relation."""
    exp_cols = tuple(expected_columns)
    exp_set = frozenset(tuple(r) for r in expected_rows)
    if actual.columns != exp_cols:
        return _emit(
            ExerciseResult(
                exercise_id,
                False,
                f"Schema mismatch: got {actual.columns}, expected {exp_cols}",
            )
        )
    if actual.rows != exp_set:
        missing = sorted(exp_set - actual.rows, key=str)
        extra = sorted(actual.rows - exp_set, key=str)
        return _emit(
            ExerciseResult(
                exercise_id,
                False,
                f"Row mismatch — missing={missing[:3]}, unexpected={extra[:3]}",
            )
        )
    return _emit(
        ExerciseResult(
            exercise_id,
            True,
            f"Exact match ({len(actual)} tuples, columns={list(actual.columns)}).",
        )
    )


def check_set(
    exercise_id: str,
    actual: Iterable[Any],
    expected: Iterable[Any],
) -> ExerciseResult:
    """Verify unordered set equality (e.g., Cypher, SPARQL, XPath, or SQL key sets)."""
    act_set = set(actual)
    exp_set = set(expected)
    if act_set != exp_set:
        return _emit(
            ExerciseResult(
                exercise_id,
                False,
                f"Set mismatch — missing={sorted(exp_set - act_set, key=str)[:4]}, "
                f"extra={sorted(act_set - exp_set, key=str)[:4]}",
            )
        )
    return _emit(ExerciseResult(exercise_id, True, f"Verified exact set of {len(act_set)} items."))


def check_scalar(
    exercise_id: str,
    actual: float | int,
    expected: float | int,
    *,
    atol: float = 1e-4,
) -> ExerciseResult:
    """Verify numeric scalar within absolute tolerance."""
    if not math.isclose(float(actual), float(expected), abs_tol=atol, rel_tol=1e-4):
        return _emit(
            ExerciseResult(
                exercise_id,
                False,
                f"Value mismatch: got {actual}, expected {expected} (atol={atol})",
            )
        )
    return _emit(ExerciseResult(exercise_id, True, f"Verified {actual} ≈ {expected}."))


def check_condition(
    exercise_id: str,
    predicate: bool | Callable[[], bool],
    detail: str,
) -> ExerciseResult:
    """Verify an arbitrary invariant predicate for open-ended engineering challenges."""
    ok = predicate() if callable(predicate) else bool(predicate)
    return _emit(ExerciseResult(exercise_id, ok, detail if ok else f"Invariant failed: {detail}"))
