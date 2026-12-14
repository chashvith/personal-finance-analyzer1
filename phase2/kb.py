"""Knowledge Base (facts + first-order logic rules) for the Personal Finance domain.

Includes:
- `Rule` and `KnowledgeBase` data structures.
- Helper `facts_from_chat_tools()` to turn offline CSV / ChatTools aggregates into ground facts.
- 4 sample facts and 4 sample rules (Section 4 starter skeleton).

TODO (Student work per Section 7):
    Add at least 15 domain rules of your own for Personal Finance below `SAMPLE_RULES`
    (e.g., over-budget alerts, savings health, anomaly risk, subscription burden,
    emergency-fund checks, category spikes, etc.).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from app.chat_tools import ChatTools

Term = Any
Fact = tuple[Any, ...]


@dataclass(frozen=True)
class Rule:
    """First-order logic Horn clause: IF all terms in `body` hold THEN `head` holds.

    Variables start with '?' (e.g., '?cat', '?amt', '?lim').
    Built-in comparisons in `body` use tuples like ('gt', '?amt', '?lim') or ('ge', '?rate', 0.2).
    """

    name: str
    head: Fact
    body: list[Fact]
    description: str = ""


@dataclass
class KnowledgeBase:
    """Stores ground facts and first-order logic rules."""

    facts: list[Fact] = field(default_factory=list)
    rules: list[Rule] = field(default_factory=list)

    def add_fact(self, fact: Fact) -> None:
        if fact not in self.facts:
            self.facts.append(fact)

    def add_rule(self, rule: Rule) -> None:
        self.rules.append(rule)

    def facts_for(self, predicate: str) -> list[Fact]:
        return [f for f in self.facts if f and f[0] == predicate]


# ---------------------------------------------------------------------------
# Starter sample facts and rules (Section 4 skeleton: 4 facts, 4 rules)
# ---------------------------------------------------------------------------
SAMPLE_FACTS: list[Fact] = [
    ("spent", "Groceries", 8500.0),
    ("budget_limit", "Groceries", 7000.0),
    ("savings_rate", "2026-02", 0.25),
    ("recurring_count", "NETFLIX", 4),
]

SAMPLE_RULES: list[Rule] = [
    Rule(
        name="R1_over_budget",
        head=("over_budget", "?cat"),
        body=[
            ("spent", "?cat", "?s"),
            ("budget_limit", "?cat", "?lim"),
            ("gt", "?s", "?lim"),
        ],
        description="If spend in category ?cat exceeds its budget limit ?lim, then ?cat is over budget.",
    ),
    Rule(
        name="R2_within_budget",
        head=("within_budget", "?cat"),
        body=[
            ("spent", "?cat", "?s"),
            ("budget_limit", "?cat", "?lim"),
            ("le", "?s", "?lim"),
        ],
        description="If spend in category ?cat is at or below its limit ?lim, then ?cat is within budget.",
    ),
    Rule(
        name="R3_healthy_savings",
        head=("healthy_savings", "?month"),
        body=[
            ("savings_rate", "?month", "?r"),
            ("ge", "?r", 0.20),
        ],
        description="If savings rate in ?month is at least 20% (0.20), savings are healthy.",
    ),
    Rule(
        name="R4_active_subscription",
        head=("active_subscription", "?merchant"),
        body=[
            ("recurring_count", "?merchant", "?n"),
            ("ge", "?n", 3),
        ],
        description="If a merchant has at least 3 recurring payments, it is an active subscription.",
    ),
]


# TODO (Student work): Add your 15+ domain rules here!
DOMAIN_RULES: list[Rule] = [
    # Example format:
    # Rule(
    #     name="R5_...",
    #     head=("...", "?x"),
    #     body=[("...", "?x", "?y"), ...],
    #     description="...",
    # ),
]


def load_sample_kb() -> KnowledgeBase:
    """Return a minimal KB containing the 4 sample facts and sample/domain rules."""
    kb = KnowledgeBase()
    for f in SAMPLE_FACTS:
        kb.add_fact(f)
    for r in SAMPLE_RULES + DOMAIN_RULES:
        kb.add_rule(r)
    return kb


def facts_from_chat_tools(
    tools: ChatTools,
    month: str | None = None,
) -> list[Fact]:
    """Convert Phase 1 ChatTools aggregates into ground FOL facts (100% offline).

    Args:
        tools: Initialized ChatTools wrapping the user's transactions DataFrame & budgets.
        month: Optional 'YYYY-MM' filter; defaults to the latest month present in `tools.df`.
    """
    facts: list[Fact] = []
    df = tools.df
    if df.empty:
        return facts

    target_month = month or str(df["date"].max().to_period("M"))
    m_start = f"{target_month}-01"
    m_end = str((pd.Timestamp(m_start) + pd.offsets.MonthEnd(0)).date())

    # 1. Category spend facts for target month
    spend = tools.run("spending_summary", {"start": m_start, "end": m_end, "group_by": "category"})
    for row in spend.get("rows", []):
        facts.append(("spent", row["key"], float(row["amount"])))
        facts.append(("tx_count", row["key"], int(row["count"])))

    # 2. Budget limit facts
    for cat, lim in (tools.budgets or {}).items():
        facts.append(("budget_limit", str(cat), float(lim)))

    # 3. Income, total spend, and savings rate for target month
    inc = tools.run("income_and_savings", {"start": m_start, "end": m_end})
    facts.append(("monthly_income", target_month, float(inc.get("income", 0.0))))
    facts.append(("monthly_spend", target_month, float(inc.get("spend", 0.0))))
    if inc.get("savings_rate") is not None:
        facts.append(("savings_rate", target_month, float(inc["savings_rate"])))

    # 4. Recurring / subscription facts (if ml API works offline)
    subs = tools.run("subscriptions")
    for s in subs.get("subscriptions", []):
        facts.append(("subscription_monthly_cost", s["merchant"], float(s["monthly_cost"])))
        facts.append(("recurring_count", s["merchant"], 3))

    # 5. Anomaly facts
    anom = tools.run("anomalies")
    for tx in anom.get("transactions", []):
        facts.append(("flagged_anomaly", tx["description"], float(tx["amount"]), tx["reason"]))

    # 6. Forecast facts
    fc = tools.run("forecast")
    for row in fc.get("by_category", []):
        facts.append(("forecast_spend", row["category"], float(row["amount"])))

    return facts


def build_kb_from_csv(
    csv_path: str | Path,
    budgets: dict[str, float] | None = None,
    month: str | None = None,
) -> tuple[KnowledgeBase, ChatTools]:
    """Load transactions CSV offline and populate a KnowledgeBase + ChatTools."""
    df = pd.read_csv(csv_path)
    tools = ChatTools(df, budgets=budgets or {})
    kb = KnowledgeBase(rules=list(SAMPLE_RULES) + list(DOMAIN_RULES))
    for fact in facts_from_chat_tools(tools, month=month):
        kb.add_fact(fact)
    return kb, tools
