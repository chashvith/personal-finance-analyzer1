"""First-order logic inference engine for BCS515B Phase 2.

The three inference operations are implemented explicitly so their behavior can be
traced step by step during the viva.

Helpers used by the engine:
    - `is_variable(x)`: True when `x` is a logic variable like '?cat'.
    - `apply_subst(term, subst)`: Substitutes bound variables recursively inside a tuple/value.
    - `eval_builtin(goal, subst)`: Evaluates built-in numeric/equality comparisons
      ('gt', 'ge', 'lt', 'le', 'eq', 'ne') once variables are bound.
    - `ProofStep` & `ProofResult`: Clean return containers used by `dialogue.py`
      to format answers and "Why?" explanations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count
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
    def resolve(value: Any, active: frozenset[str]) -> Any:
        if is_variable(value):
            if value not in subst or value in active:
                return value
            return resolve(subst[value], active | {value})
        if isinstance(value, tuple):
            return tuple(resolve(item, active) for item in value)
        if isinstance(value, list):
            return [resolve(item, active) for item in value]
        return value

    return resolve(term, frozenset())


def eval_builtin(term: Fact, subst: dict[str, Any]) -> bool | None:
    """Evaluate a built-in comparison tuple such as ('gt', '?s', '?lim').

    Returns:
        True/False if `term` is a built-in and both operands are ground values;
        None if `term` is NOT a built-in predicate (or operands are still unbound).
    """
    if not isinstance(term, (tuple, list)) or len(term) != 3 or term[0] not in BUILTIN_OPS:
        return None
    left = apply_subst(term[1], subst)
    right = apply_subst(term[2], subst)
    if is_variable(left) or is_variable(right):
        return None
    return bool(BUILTIN_OPS[term[0]](left, right))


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
    bindings = dict(subst or {})

    def occurs(variable: str, term: Any) -> bool:
        term = apply_subst(term, bindings)
        if term == variable:
            return True
        if isinstance(term, (tuple, list)):
            return any(occurs(variable, item) for item in term)
        return False

    def unify_terms(left: Any, right: Any) -> bool:
        left = apply_subst(left, bindings)
        right = apply_subst(right, bindings)
        if left == right:
            return True
        if is_variable(left):
            if occurs(left, right):
                return False
            bindings[left] = right
            return True
        if is_variable(right):
            if occurs(right, left):
                return False
            bindings[right] = left
            return True
        if isinstance(left, (tuple, list)) and type(left) is type(right):
            return len(left) == len(right) and all(
                unify_terms(a, b) for a, b in zip(left, right)
            )
        return False

    return bindings if unify_terms(x, y) else None


def _is_builtin(term: Any) -> bool:
    return (
        isinstance(term, (tuple, list))
        and len(term) == 3
        and term[0] in BUILTIN_OPS
    )


def _resolved_subst(subst: dict[str, Any]) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    for variable in subst:
        value = apply_subst(variable, subst)
        if value != variable:
            resolved[variable] = value
    return resolved


def _unique_facts(facts: list[Fact]) -> list[Fact]:
    unique: list[Fact] = []
    for fact in facts:
        if fact not in unique:
            unique.append(fact)
    return unique


def _match_body(
    body: list[Fact],
    facts: list[Fact],
    subst: dict[str, Any],
    proofs: dict[Fact, ProofStep],
) -> list[tuple[dict[str, Any], list[ProofStep]]]:
    """Find substitutions satisfying a rule body, deferring unbound built-ins."""
    if not body:
        return [(subst, [])]

    for index, goal in enumerate(body):
        remaining = body[:index] + body[index + 1 :]
        if _is_builtin(goal):
            result = eval_builtin(goal, subst)
            if result is None:
                continue
            if not result:
                return []
            child = ProofStep(
                goal=apply_subst(goal, subst),
                rule_name=None,
                subst=_resolved_subst(subst),
                detail="builtin",
            )
            return [
                (next_subst, [child, *children])
                for next_subst, children in _match_body(remaining, facts, subst, proofs)
            ]

        matches: list[tuple[dict[str, Any], list[ProofStep]]] = []
        for fact in facts:
            next_subst = unify(goal, fact, subst)
            if next_subst is None:
                continue
            child = proofs.get(fact) or ProofStep(
                goal=fact,
                rule_name=None,
                subst=_resolved_subst(next_subst),
                detail="fact",
            )
            matches.extend(
                (final_subst, [child, *children])
                for final_subst, children in _match_body(
                    remaining, facts, next_subst, proofs
                )
            )
        return matches

    return []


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
    facts = _unique_facts(list(kb.facts))
    proofs: dict[Fact, ProofStep] = {
        fact: ProofStep(goal=fact, rule_name=None, detail="fact") for fact in facts
    }
    trace: list[ProofStep] = []

    for _ in range(max(0, max_steps)):
        added = False
        for rule in kb.rules:
            for subst, children in _match_body(rule.body, facts, {}, proofs):
                derived = apply_subst(rule.head, subst)
                if any(is_variable(item) for item in _variables_in(derived)):
                    continue
                if derived in facts:
                    continue
                step = ProofStep(
                    goal=derived,
                    rule_name=rule.name,
                    subst=_resolved_subst(subst),
                    children=children,
                )
                facts.append(derived)
                proofs[derived] = step
                trace.append(step)
                added = True
        if not added:
            break
    return facts, trace


def _variables_in(term: Any) -> set[str]:
    if is_variable(term):
        return {term}
    if isinstance(term, (tuple, list)):
        variables: set[str] = set()
        for item in term:
            variables.update(_variables_in(item))
        return variables
    return set()


class _FreshVariables:
    def __init__(self, kb: KnowledgeBase, goal: Fact, subst: dict[str, Any]) -> None:
        used = _variables_in(goal) | set(subst)
        for rule in kb.rules:
            used |= _variables_in(rule.head)
            for literal in rule.body:
                used |= _variables_in(literal)
        for fact in kb.facts:
            used |= _variables_in(fact)
        self.used = used
        self.serial = count()

    def standardize(self, rule: Rule) -> Rule:
        variables = _variables_in(rule.head)
        for literal in rule.body:
            variables |= _variables_in(literal)
        rename: dict[str, str] = {}
        for variable in sorted(variables):
            while True:
                candidate = f"?__rule{next(self.serial)}_{variable[1:]}"
                if candidate not in self.used:
                    break
            rename[variable] = candidate
            self.used.add(candidate)
        return Rule(
            name=rule.name,
            head=apply_subst(rule.head, rename),
            body=[apply_subst(literal, rename) for literal in rule.body],
            description=rule.description,
        )


def _variant_key(term: Any) -> Any:
    names: dict[str, str] = {}

    def normalize(value: Any) -> Any:
        if is_variable(value):
            if value not in names:
                names[value] = f"?v{len(names)}"
            return names[value]
        if isinstance(value, tuple):
            return tuple(normalize(item) for item in value)
        if isinstance(value, list):
            return [normalize(item) for item in value]
        return value

    return normalize(term)


def _prove_goals(
    kb: KnowledgeBase,
    goals: list[Fact],
    subst: dict[str, Any],
    depth: int,
    max_depth: int,
    fresh: _FreshVariables,
    active: frozenset[Any],
) -> list[tuple[dict[str, Any], list[ProofStep]]]:
    if not goals:
        return [(subst, [])]

    for index, goal in enumerate(goals):
        remaining = goals[:index] + goals[index + 1 :]
        if _is_builtin(goal):
            result = eval_builtin(goal, subst)
            if result is None:
                continue
            if not result:
                return []
            child = ProofStep(
                goal=apply_subst(goal, subst),
                rule_name=None,
                subst=_resolved_subst(subst),
                detail="builtin",
            )
            return [
                (final_subst, [child, *children])
                for final_subst, children in _prove_goals(
                    kb, remaining, subst, depth, max_depth, fresh, active
                )
            ]

        matches: list[tuple[dict[str, Any], list[ProofStep]]] = []
        for next_subst, child in _prove_goal(
            kb, goal, subst, depth + 1, max_depth, fresh, active
        ):
            matches.extend(
                (final_subst, [child, *children])
                for final_subst, children in _prove_goals(
                    kb, remaining, next_subst, depth, max_depth, fresh, active
                )
            )
        return matches

    return []


def _prove_goal(
    kb: KnowledgeBase,
    goal: Fact,
    subst: dict[str, Any],
    depth: int,
    max_depth: int,
    fresh: _FreshVariables,
    active: frozenset[Any],
) -> list[tuple[dict[str, Any], ProofStep]]:
    if depth > max_depth:
        return []

    goal = apply_subst(goal, subst)
    if _is_builtin(goal):
        if eval_builtin(goal, subst):
            return [
                (
                    subst,
                    ProofStep(
                        goal=goal,
                        rule_name=None,
                        subst=_resolved_subst(subst),
                        detail="builtin",
                    ),
                )
            ]
        return []

    matches: list[tuple[dict[str, Any], ProofStep]] = []
    for fact in kb.facts:
        next_subst = unify(goal, fact, subst)
        if next_subst is not None:
            matches.append(
                (
                    next_subst,
                    ProofStep(
                        goal=apply_subst(goal, next_subst),
                        rule_name=None,
                        subst=_resolved_subst(next_subst),
                        detail="fact",
                    ),
                )
            )

    key = _variant_key(goal)
    if key in active:
        return matches
    next_active = active | {key}
    for rule in kb.rules:
        standardized = fresh.standardize(rule)
        rule_subst = unify(goal, standardized.head, subst)
        if rule_subst is None:
            continue
        for final_subst, children in _prove_goals(
            kb,
            standardized.body,
            rule_subst,
            depth,
            max_depth,
            fresh,
            next_active,
        ):
            matches.append(
                (
                    final_subst,
                    ProofStep(
                        goal=apply_subst(standardized.head, final_subst),
                        rule_name=rule.name,
                        subst=_resolved_subst(final_subst),
                        children=children,
                    ),
                )
            )
    return matches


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

    Rule variables are standardized apart for each application. Built-in comparisons
    are evaluated after their operands are bound, and `max_depth` bounds recursion.
    """
    if depth > max_depth:
        return ProofResult(proved=False)

    initial_subst = dict(subst or {})
    fresh = _FreshVariables(kb, goal, initial_subst)
    matches = _prove_goal(
        kb, goal, initial_subst, depth, max_depth, fresh, frozenset()
    )
    solutions: list[dict[str, Any]] = []
    proof_trees: list[ProofStep] = []
    seen_solutions: set[Any] = set()
    for final_subst, proof in matches:
        resolved = _resolved_subst(final_subst)
        answer = apply_subst(goal, resolved)
        if answer not in seen_solutions:
            seen_solutions.add(answer)
            solutions.append(resolved)
        proof_trees.append(proof)
    return ProofResult(
        proved=bool(solutions),
        solutions=solutions,
        proof_trees=proof_trees,
    )
