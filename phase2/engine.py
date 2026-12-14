"""Inference Engine Starter Skeleton (BCS515B Phase 2 - Section 4).

IMPORTANT (Section 7):
    You MUST implement `unify()`, `forward_chain()`, and `backward_chain()` yourselves
    and be able to trace them step-by-step at the viva.

Provided helpers (you may call these from your engine):
    - `is_variable(x)`: True when `x` is a logic variable like '?cat'.
    - `apply_subst(term, subst)`: Substitutes bound variables recursively inside a tuple/value.
    - `eval_builtin(goal, subst)`: Evaluates built-in numeric/equality comparisons
      ('gt', 'ge', 'lt', 'le', 'eq', 'ne') once variables are bound.
    - `ProofStep` & `ProofResult`: Clean return containers used by `dialogue.py`
      to format answers and "Why?" explanations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from phase2.kb import Fact, KnowledgeBase, Rule

BUILTIN_OPS = {
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
}


@dataclass
class ProofStep:
    """One step recorded during forward or backward chaining for 'Why?' explanations."""

    goal: Fact
    rule_name: str | None  # None when satisfied directly by a ground fact or builtin
    subst: dict[str, Any] = field(default_factory=dict)
    children: list["ProofStep"] = field(default_factory=list)
    detail: str = ""


@dataclass
class ProofResult:
    """Result returned by backward_chain() to the dialogue manager."""

    proved: bool
    solutions: list[dict[str, Any]] = field(default_factory=list)
    proof_trees: list[ProofStep] = field(default_factory=list)


def is_variable(term: Any) -> bool:
    """Return True if `term` is a first-order logic variable (strings starting with '?')."""
    return isinstance(term, str) and term.startswith("?")


def apply_subst(term: Any, subst: dict[str, Any]) -> Any:
    """Recursively replace variables in `term` using `subst`."""
    if is_variable(term):
        if term in subst:
            return apply_subst(subst[term], subst)
        return term
    if isinstance(term, tuple):
        return tuple(apply_subst(t, subst) for t in term)
    if isinstance(term, list):
        return [apply_subst(t, subst) for t in term]
    return term


def eval_builtin(term: Fact, subst: dict[str, Any]) -> bool | None:
    """Evaluate a built-in comparison tuple such as ('gt', '?s', '?lim').

    Returns:
        True/False if `term` is a built-in and both operands are ground values;
        None if `term` is NOT a built-in predicate (or operands are still unbound).
    """
    if not term or term[0] not in BUILTIN_OPS or len(term) != 3:
        return None
    left = apply_subst(term[1], subst)
    right = apply_subst(term[2], subst)
    if is_variable(left) or is_variable(right):
        return False
    return bool(BUILTIN_OPS[term[0]](left, right))


# ===========================================================================
# TODO (Student implementation required - Section 4 & Section 7)
# ===========================================================================

def unify(x: Any, y: Any, subst: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Unify two terms/predicates `x` and `y` under an existing substitution `subst`.

    Args:
        x: A term, variable (e.g. '?cat'), constant (e.g. 'Groceries'), or fact tuple.
        y: Another term, variable, constant, or fact tuple.
        subst: Current variable bindings dict (defaults to `{}` when None).

    Returns:
        A new dict of bindings `{var: value, ...}` if `x` and `y` unify, or `None` on failure.
        Do not mutate the caller's `subst` in place.

    Sample inputs & outputs:
        >>> unify(('spent', '?cat', '?amt'), ('spent', 'Groceries', 8500.0), {})
        {'?cat': 'Groceries', '?amt': 8500.0}
        >>> unify(('over_budget', 'Groceries'), ('over_budget', 'Rent'), {})
        None
        >>> unify('?x', 'Groceries', {'?x': 'Rent'})
        None
        >>> unify('?x', 'Groceries', {'?x': 'Groceries'})
        {'?x': 'Groceries'}
    """
    raise NotImplementedError("TODO: Implement unify(x, y, subst) in phase2/engine.py")


def forward_chain(kb: KnowledgeBase, max_steps: int = 50) -> tuple[list[Fact], list[ProofStep]]:
    """Derive all new facts entailed by `kb.facts` and `kb.rules` (data-driven).

    Args:
        kb: KnowledgeBase containing initial facts and Horn rules.
        max_steps: Safety limit on inference iterations.

    Returns:
        (derived_facts, trace) where:
            - derived_facts: list of all known + newly inferred facts.
            - trace: list of ProofStep objects recording which rule fired at each step
              and with what variable substitution `{...}` (used for level-by-level trees).

    Sample inputs & outputs (using load_sample_kb()):
        Initial facts include ('spent', 'Groceries', 8500.0) and ('budget_limit', 'Groceries', 7000.0).
        Rule R1_over_budget fires with subst {'?cat': 'Groceries', '?s': 8500.0, '?lim': 7000.0}
        and derives ('over_budget', 'Groceries').
    """
    raise NotImplementedError("TODO: Implement forward_chain(kb, max_steps) in phase2/engine.py")


def backward_chain(
    kb: KnowledgeBase,
    goal: Fact,
    subst: dict[str, Any] | None = None,
    depth: int = 0,
    max_depth: int = 12,
) -> ProofResult:
    """Prove `goal` starting from the query and working backward through `kb.rules` & `kb.facts`.

    Args:
        kb: KnowledgeBase containing facts and rules.
        goal: Query tuple, e.g. ('over_budget', 'Groceries') or ('over_budget', '?cat').
        subst: Current substitution dictionary (default `{}`).
        depth: Current recursion depth (to prevent infinite loops).
        max_depth: Maximum recursion depth allowed.

    Returns:
        ProofResult(
            proved=True/False,
            solutions=[{...}, ...],   # one substitution dict per valid proof
            proof_trees=[ProofStep(...), ...],  # proof trees for 'Why?' explanations
        )

    Implementation hints:
        1. Check `depth > max_depth` -> return ProofResult(proved=False).
        2. Apply `subst` to `goal`.
        3. If `eval_builtin(goal, subst)` is not None:
           return ProofResult(proved=True, solutions=[subst], proof_trees=[ProofStep(goal, None, subst, detail="builtin")])
           when True, else ProofResult(proved=False).
        4. Check every fact in `kb.facts`: if `unify(goal, fact, subst)` succeeds, record a solution & ProofStep.
        5. Check every rule in `kb.rules`: standardize/rename rule variables (e.g., `?x` -> `?x_d0`) so
           recursive/multi-rule calls don't collide, unify `goal` with `rule.head`, and recursively
           prove all subgoals in `rule.body` in sequence, threading substitutions forward!
    """
    raise NotImplementedError("TODO: Implement backward_chain(kb, goal, subst) in phase2/engine.py")
