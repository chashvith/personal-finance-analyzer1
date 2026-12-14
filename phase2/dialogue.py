"""Dialogue Manager & Explainability ('Why?') for Phase 2 (Offline).

Handles:
- Conversation history & pending slot memory (follow-up questions when info is missing).
- Mapping intents + slots into FOL goals for `backward_chain()`.
- Formatting proof trees from `ProofResult` so the user can ask "Why?".
- Never fabricates answers outside the KnowledgeBase (Requirement 2).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from phase2.engine import ProofResult, ProofStep, backward_chain
from phase2.intent import IntentRecognizer, IntentResult
from phase2.kb import Fact, KnowledgeBase

OFFLINE_FAQS = {
    "privacy": "Offline Phase 2 runs 100% locally on your machine. No transaction data or prompts leave your device.",
    "offline": "Yes, Phase 2 works completely offline using TF-IDF intent matching and first-order logic rules.",
    "upload": "Load any bank/UPI CSV statement using `build_kb_from_csv()` or the Streamlit sidebar.",
    "anomal": "Anomalies flag duplicate charges or amounts far above normal for their category as a prompt to review.",
    "correct": "You can update facts or budgets directly in the Knowledge Base or via follow-up prompts.",
}


def format_proof_tree(step: ProofStep, indent: int = 0) -> str:
    """Render a ProofStep tree into a human-readable explanation for 'Why?' queries."""
    pad = "  " * indent
    rule_tag = f" [Rule: {step.rule_name}]" if step.rule_name else " [Fact/Check]"
    subst_tag = f" with {step.subst}" if step.subst else ""
    line = f"{pad}- {step.goal}{rule_tag}{subst_tag}"
    if step.detail:
        line += f" ({step.detail})"
    lines = [line]
    for child in step.children:
        lines.append(format_proof_tree(child, indent + 1))
    return "\n".join(lines)


@dataclass
class PendingQuestion:
    intent: str
    missing_slot: str
    slots: dict[str, str] = field(default_factory=dict)


class DialogueManager:
    """Stateful offline dialogue manager backed by IntentRecognizer + KnowledgeBase."""

    def __init__(self, kb: KnowledgeBase, recognizer: IntentRecognizer | None = None) -> None:
        self.kb = kb
        self.recognizer = recognizer or IntentRecognizer()
        self.history: list[dict[str, str]] = []
        self.pending: PendingQuestion | None = None
        self.last_goal: Fact | None = None
        self.last_result: ProofResult | None = None
        self.last_summary: str = ""

    def known_categories(self) -> list[str]:
        cats = {str(f[1]) for f in self.kb.facts if len(f) >= 2 and f[0] in {"spent", "budget_limit", "forecast_spend"}}
        return sorted(cats)

    def known_merchants(self) -> list[str]:
        merchants = {str(f[1]) for f in self.kb.facts if len(f) >= 2 and f[0] in {"recurring_count", "subscription_monthly_cost"}}
        return sorted(merchants)

    def known_months(self) -> list[str]:
        months = {str(f[1]) for f in self.kb.facts if len(f) >= 2 and f[0] in {"savings_rate", "monthly_income", "monthly_spend"}}
        return sorted(months)

    def _record(self, user_text: str, bot_text: str, intent: str, goal: Fact | None = None) -> dict[str, Any]:
        self.history.append({"role": "user", "text": user_text})
        self.history.append({"role": "assistant", "text": bot_text})
        return {
            "text": bot_text,
            "intent": intent,
            "goal": goal,
            "proved": self.last_result.proved if self.last_result else None,
            "source": "logic-kb",
        }

    def _run_goal(self, goal: Fact, success_fmt, failure_fmt, user_text: str, intent: str) -> dict[str, Any]:
        self.last_goal = goal
        try:
            res = backward_chain(self.kb, goal)
        except NotImplementedError as exc:
            self.last_result = None
            msg = (
                f"Intent matched `{intent}` -> goal `{goal}`, but inference is not implemented yet: {exc}\n"
                "Once you implement `unify()`, `forward_chain()`, and `backward_chain()` in `phase2/engine.py`, "
                "I will prove this goal and explain why."
            )
            return self._record(user_text, msg, intent, goal)

        self.last_result = res
        if res.proved:
            msg = success_fmt(res)
            self.last_summary = msg
        else:
            msg = failure_fmt(res)
            self.last_summary = msg
        return self._record(user_text, msg, intent, goal)

    def _handle_pending(self, user_text: str) -> dict[str, Any] | None:
        if self.pending is None:
            return None
        q_low = user_text.strip().lower()
        if q_low in {"why", "why?", "help", "cancel", "nevermind"} or q_low.endswith("?"):
            self.pending = None
            return None

        slots = self.recognizer.extract_slots(
            user_text,
            self.known_categories(),
            self.known_merchants(),
            self.known_months(),
        )
        pending = self.pending

        if pending.missing_slot == "category":
            cat = slots.get("category") or user_text.strip()
            # Match case-insensitively against known categories if possible
            for known in self.known_categories():
                if known.lower() == cat.lower():
                    cat = known
                    break
            pending.slots["category"] = cat
            self.pending = None
            return self._execute_intent(IntentResult(pending.intent, 1.0, pending.slots), user_text)

        if pending.missing_slot == "budget_limit":
            m = re.search(r"(\d[\d,]*(?:\.\d+)?)", user_text)
            if not m:
                return self._record(
                    user_text,
                    f"Please enter a numeric budget limit in ₹ for {pending.slots['category']} (for example, 7000).",
                    "follow_up",
                )
            limit_val = float(m.group(1).replace(",", ""))
            cat = pending.slots["category"]
            self.kb.add_fact(("budget_limit", cat, limit_val))
            self.pending = None
            return self._execute_intent(IntentResult(pending.intent, 1.0, pending.slots), user_text)

        if pending.missing_slot == "month":
            month = slots.get("month")
            if not month:
                return self._record(
                    user_text,
                    f"Please specify a month (available: {', '.join(self.known_months()) or 'e.g. 2026-02'}).",
                    "follow_up",
                )
            pending.slots["month"] = month
            self.pending = None
            return self._execute_intent(IntentResult(pending.intent, 1.0, pending.slots), user_text)

        self.pending = None
        return None

    def _has_fact(self, pred: str, key: str) -> bool:
        return any(len(f) >= 2 and f[0] == pred and str(f[1]).lower() == key.lower() for f in self.kb.facts)

    def _execute_intent(self, res: IntentResult, user_text: str) -> dict[str, Any]:
        intent = res.intent
        slots = res.slots

        if intent == "greeting":
            return self._record(
                user_text,
                "Hello! I am your offline Personal Finance logic assistant. Ask about budgets, spending, savings health, subscriptions, or anomalies — and ask 'Why?' anytime.",
                intent,
            )

        if intent == "help":
            return self._record(
                user_text,
                "I answer strictly from your Knowledge Base using backward chaining:\n"
                "- Budget checks: 'Am I over budget on Groceries?'\n"
                "- Savings health: 'Is my savings rate healthy?'\n"
                "- Subscriptions: 'Is NETFLIX an active subscription?'\n"
                "- Spending & anomalies: 'How much did I spend on Groceries?', 'Any unusual transactions?'\n"
                "- Explainability: 'Why?'",
                intent,
            )

        if intent == "why":
            if not self.last_goal or not self.last_result:
                return self._record(user_text, "Ask me a finance question first, then ask 'Why?' to see the proof tree.", intent)
            if not self.last_result.proof_trees:
                return self._record(
                    user_text,
                    f"Goal `{self.last_goal}` could not be proved from the current facts and rules.",
                    intent,
                    self.last_goal,
                )
            trees = "\n\n".join(format_proof_tree(t) for t in self.last_result.proof_trees)
            return self._record(user_text, f"Proof for `{self.last_goal}`:\n{trees}", intent, self.last_goal)

        if intent in {"over_budget", "within_budget"}:
            # Handle plural "which categories are over budget?" without a slot
            if re.search(r"\b(which|what|all|any)\b", user_text.lower()) and "category" not in slots:
                goal = (intent, "?cat")
                return self._run_goal(
                    goal,
                    lambda r: f"Proved `{intent}` for: " + ", ".join(str(s.get("?cat")) for s in r.solutions if "?cat" in s) + ". (Ask 'Why?' for rules used.)",
                    lambda r: f"No category satisfies `{intent}` based on current facts and rules.",
                    user_text,
                    intent,
                )
            cat = slots.get("category")
            if not cat:
                cats = ", ".join(self.known_categories()[:6]) or "Groceries, Dining Out, Rent"
                self.pending = PendingQuestion(intent=intent, missing_slot="category", slots=dict(slots))
                return self._record(user_text, f"Which category should I check? (Available: {cats})", "follow_up")

            if not self._has_fact("budget_limit", cat):
                self.pending = PendingQuestion(intent=intent, missing_slot="budget_limit", slots={"category": cat})
                return self._record(
                    user_text,
                    f"I don't have a monthly budget limit recorded for {cat}. What budget limit (in ₹) should I use?",
                    "follow_up",
                )

            goal = (intent, cat)
            label = "over budget" if intent == "over_budget" else "within budget"
            return self._run_goal(
                goal,
                lambda r: f"YES — {cat} is {label}. (Ask 'Why?' to see the rules and facts used.)",
                lambda r: f"NO — {cat} is not {label} according to the knowledge base.",
                user_text,
                intent,
            )

        if intent == "savings_health":
            months = self.known_months()
            month = slots.get("month") or (months[-1] if len(months) == 1 else None)
            if not month:
                self.pending = PendingQuestion(intent=intent, missing_slot="month", slots=dict(slots))
                return self._record(
                    user_text,
                    f"Which month should I check savings health for? (Available: {', '.join(months) or 'e.g. 2026-02'})",
                    "follow_up",
                )
            goal = ("healthy_savings", month)
            return self._run_goal(
                goal,
                lambda r: f"YES — your savings in {month} are healthy. (Ask 'Why?' to see the proof.)",
                lambda r: f"NO — your savings in {month} did not meet the healthy-savings rule.",
                user_text,
                intent,
            )

        if intent == "subscriptions":
            merch = slots.get("merchant") or "?merchant"
            goal = ("active_subscription", merch)
            if merch == "?merchant":
                return self._run_goal(
                    goal,
                    lambda r: "Active subscriptions proved: " + ", ".join(str(s.get("?merchant")) for s in r.solutions if "?merchant" in s),
                    lambda r: "No active subscriptions could be proved from the knowledge base.",
                    user_text,
                    intent,
                )
            return self._run_goal(
                goal,
                lambda r: f"YES — {merch} is an active subscription.",
                lambda r: f"NO — {merch} is not an active subscription.",
                user_text,
                intent,
            )

        if intent == "spending_summary":
            cat = slots.get("category")
            if cat:
                goal = ("spent", cat, "?amount")
                return self._run_goal(
                    goal,
                    lambda r: f"Total spend on {cat}: ₹{r.solutions[0].get('?amount', 0):,.2f}.",
                    lambda r: f"I have no recorded spend fact for {cat}.",
                    user_text,
                    intent,
                )
            goal = ("spent", "?cat", "?amount")
            return self._run_goal(
                goal,
                lambda r: "Recorded category spend:\n" + "\n".join(
                    f"- {s.get('?cat')}: ₹{s.get('?amount', 0):,.2f}" for s in r.solutions[:8]
                ),
                lambda r: "No spending facts are loaded in the knowledge base.",
                user_text,
                intent,
            )

        if intent == "anomalies":
            goal = ("flagged_anomaly", "?desc", "?amount", "?reason")
            return self._run_goal(
                goal,
                lambda r: "Flagged anomalies:\n" + "\n".join(
                    f"- {s.get('?desc')}: ₹{s.get('?amount', 0):,.2f} ({s.get('?reason')})" for s in r.solutions[:8]
                ),
                lambda r: "No anomalies are flagged in the current knowledge base.",
                user_text,
                intent,
            )

        if intent == "forecast":
            cat = slots.get("category") or "?cat"
            goal = ("forecast_spend", cat, "?amount")
            return self._run_goal(
                goal,
                lambda r: "Forecasted next-month spend:\n" + "\n".join(
                    f"- {s.get('?cat', cat)}: ₹{s.get('?amount', 0):,.2f}" for s in r.solutions[:8]
                ),
                lambda r: "No forecast facts are available in the knowledge base.",
                user_text,
                intent,
            )

        if intent == "app_faq":
            q = user_text.lower()
            for key, ans in OFFLINE_FAQS.items():
                if key in q:
                    return self._record(user_text, ans, intent)
            return self._record(user_text, OFFLINE_FAQS["offline"], intent)

        return self._record(
            user_text,
            "I don't know — that question is outside my Personal Finance knowledge base, and I will not make up an answer.",
            "out_of_domain",
        )

    def reply(self, user_text: str) -> dict[str, Any]:
        """Process one user turn and return response metadata + text."""
        pending_out = self._handle_pending(user_text)
        if pending_out is not None:
            return pending_out

        res = self.recognizer.classify(
            user_text,
            known_categories=self.known_categories(),
            known_merchants=self.known_merchants(),
            known_months=self.known_months(),
        )
        return self._execute_intent(res, user_text)
