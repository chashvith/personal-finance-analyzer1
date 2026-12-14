"""Knowledge Base (facts + first-order logic rules) for the Personal Finance domain.

Includes:
- `Rule` and `KnowledgeBase` data structures.
- Helper `facts_from_chat_tools()` to turn offline CSV / ChatTools aggregates into ground facts.
- 4 sample facts and rules, plus explainable finance heuristics.

The heuristic thresholds below are transparent examples, not financial advice.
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


DOMAIN_RULES: list[Rule] = [
    Rule(
        name="R5_high_category_spend",
        head=("high_category_spend", "?cat"),
        body=[("spent", "?cat", "?amount"), ("ge", "?amount", 10000)],
        description="A category with at least ₹10,000 recorded spend is marked high-spend.",
    ),
    Rule(
        name="R6_low_category_spend",
        head=("low_category_spend", "?cat"),
        body=[("spent", "?cat", "?amount"), ("lt", "?amount", 1000)],
        description="A category with less than ₹1,000 recorded spend is marked low-spend.",
    ),
    Rule(
        name="R7_frequent_category_activity",
        head=("frequent_category_activity", "?cat"),
        body=[("tx_count", "?cat", "?count"), ("ge", "?count", 10)],
        description="Ten or more transactions in a category indicate frequent activity.",
    ),
    Rule(
        name="R8_occasional_category_activity",
        head=("occasional_category_activity", "?cat"),
        body=[("tx_count", "?cat", "?count"), ("le", "?count", 2)],
        description="At most two transactions in a category indicate occasional activity.",
    ),
    Rule(
        name="R9_anomaly_requires_review",
        head=("review_transaction", "?description", "?reason"),
        body=[("flagged_anomaly", "?description", "?amount", "?reason")],
        description="Every anomaly flag is a prompt to review the transaction, not proof of fraud.",
    ),
    Rule(
        name="R10_high_value_anomaly",
        head=("high_value_anomaly", "?description", "?amount"),
        body=[
            ("flagged_anomaly", "?description", "?amount", "?reason"),
            ("ge", "?amount", 5000),
        ],
        description="An anomaly of at least ₹5,000 is marked high-value for review.",
    ),
    Rule(
        name="R11_high_income_month",
        head=("high_income_month", "?month"),
        body=[("monthly_income", "?month", "?income"), ("ge", "?income", 50000)],
        description="Monthly income of at least ₹50,000 is classified as high by this heuristic.",
    ),
    Rule(
        name="R12_low_income_month",
        head=("low_income_month", "?month"),
        body=[("monthly_income", "?month", "?income"), ("lt", "?income", 20000)],
        description="Monthly income below ₹20,000 is classified as low by this heuristic.",
    ),
    Rule(
        name="R13_high_spending_month",
        head=("high_spending_month", "?month"),
        body=[("monthly_spend", "?month", "?spend"), ("ge", "?spend", 50000)],
        description="Monthly spend of at least ₹50,000 is classified as high by this heuristic.",
    ),
    Rule(
        name="R14_low_spending_month",
        head=("low_spending_month", "?month"),
        body=[("monthly_spend", "?month", "?spend"), ("lt", "?spend", 10000)],
        description="Monthly spend below ₹10,000 is classified as low by this heuristic.",
    ),
    Rule(
        name="R15_low_savings_rate",
        head=("low_savings_rate", "?month"),
        body=[("savings_rate", "?month", "?rate"), ("lt", "?rate", 0.10)],
        description="A savings rate below 10% is marked low by this heuristic.",
    ),
    Rule(
        name="R16_strong_savings_rate",
        head=("strong_savings_rate", "?month"),
        body=[("savings_rate", "?month", "?rate"), ("ge", "?rate", 0.30)],
        description="A savings rate of at least 30% is marked strong by this heuristic.",
    ),
    Rule(
        name="R17_costly_subscription",
        head=("costly_subscription", "?merchant"),
        body=[
            ("subscription_monthly_cost", "?merchant", "?cost"),
            ("ge", "?cost", 2000),
        ],
        description="A recurring payment costing at least ₹2,000 monthly is marked costly.",
    ),
    Rule(
        name="R18_forecast_above_actual",
        head=("forecast_increase", "?category"),
        body=[
            ("forecast_spend", "?category", "?forecast"),
            ("spent", "?category", "?actual"),
            ("gt", "?forecast", "?actual"),
        ],
        description="A category forecast above its recorded spend signals a possible increase.",
    ),
    Rule(
        name="R19_forecast_not_above_actual",
        head=("forecast_not_increasing", "?category"),
        body=[
            ("forecast_spend", "?category", "?forecast"),
            ("spent", "?category", "?actual"),
            ("le", "?forecast", "?actual"),
        ],
        description="A category forecast at or below recorded spend is not marked as increasing.",
    ),
    Rule(
        name="R20_high_activity_over_budget",
        head=("high_activity_over_budget", "?category"),
        body=[
            ("over_budget", "?category"),
            ("tx_count", "?category", "?count"),
            ("ge", "?count", 10),
        ],
        description="An over-budget category with at least ten transactions is flagged for attention.",
    ),
    Rule(
        name="R21_low_income_and_savings_caution",
        head=("financial_caution", "?month"),
        body=[
            ("monthly_income", "?month", "?income"),
            ("savings_rate", "?month", "?rate"),
            ("lt", "?income", 30000),
            ("lt", "?rate", 0.10),
        ],
        description="Low income below ₹30,000 combined with savings below 10% raises a review cue.",
    ),
    Rule(
        name="R22_high_spend_frequent_category",
        head=("high_spend_frequent_category", "?category"),
        body=[
            ("spent", "?category", "?amount"),
            ("tx_count", "?category", "?count"),
            ("ge", "?amount", 10000),
            ("ge", "?count", 10),
        ],
        description="At least ₹10,000 spend across ten or more transactions marks frequent high spend.",
    ),
    Rule(
        name="R23_established_recurring_payment",
        head=("established_recurring_payment", "?merchant"),
        body=[("recurring_count", "?merchant", "?count"), ("ge", "?count", 6)],
        description="Six or more recurring observations mark an established recurring payment.",
    ),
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
