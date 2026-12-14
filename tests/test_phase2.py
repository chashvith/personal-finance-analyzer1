import pandas as pd
import pytest

from app.chat_tools import ChatTools
from phase2 import dialogue, engine
from phase2.intent import IntentRecognizer
from phase2.kb import facts_from_chat_tools, load_sample_kb


def _sample_tools() -> ChatTools:
    rows = [
        ("2026-02-01", "SALARY ACME", 50000.0, "credit", "Income"),
        ("2026-02-03", "UPI/BIGBASKET/1", 8500.0, "debit", "Groceries"),
        ("2026-02-10", "UPI/SWIGGY/2", 1200.0, "debit", "Dining Out"),
    ]
    df = pd.DataFrame(rows, columns=["date", "description", "amount", "type", "category"])

    class FakeApi:
        def find_recurring(self, _df):
            return pd.DataFrame(
                {
                    "merchant": ["NETFLIX"],
                    "avg_amount": [649.0],
                    "frequency_days": [30],
                    "last_seen": [pd.Timestamp("2026-02-09")],
                    "next_due": [pd.Timestamp("2026-03-11")],
                }
            )

        def find_anomalies(self, _df):
            return _df.assign(is_anomaly=[0, 1, 0], anomaly_reason=["", "high grocery spend", ""])

        def forecast(self, _df):
            return pd.DataFrame({"category": ["Groceries"], "forecast_amount": [8500.0]})

    return ChatTools(df, api=FakeApi(), budgets={"Groceries": 7000.0, "Dining Out": 3000.0})


def test_intent_recognizer_classification_and_slots():
    rec = IntentRecognizer()
    cats = ["Groceries", "Dining Out", "Rent"]
    months = ["2026-01", "2026-02"]

    r1 = rec.classify("Am I over budget on groceries?", known_categories=cats, known_months=months)
    assert r1.intent == "over_budget"
    assert r1.slots["category"] == "Groceries"

    r1b = rec.classify("Am I within budget on groceries?", known_categories=cats, known_months=months)
    assert r1b.intent == "within_budget"
    assert r1b.slots["category"] == "Groceries"

    r2 = rec.classify("Is my savings rate healthy in February?", known_categories=cats, known_months=months)
    assert r2.intent == "savings_health"
    assert r2.slots["month"] == "2026-02"

    r3 = rec.classify("Why?")
    assert r3.intent == "why"

    r4 = rec.classify("Who won the cricket world cup?")
    assert r4.intent == "out_of_domain"


def test_kb_sample_and_chat_tools_fact_conversion():
    sample = load_sample_kb()
    assert len(sample.facts) == 4
    assert len(sample.rules) >= 4

    facts = facts_from_chat_tools(_sample_tools(), month="2026-02")
    assert ("spent", "Groceries", 8500.0) in facts
    assert ("budget_limit", "Groceries", 7000.0) in facts
    assert ("monthly_income", "2026-02", 50000.0) in facts
    assert ("recurring_count", "NETFLIX", 3) in facts
    assert ("flagged_anomaly", "UPI/BIGBASKET/1", 8500.0, "high grocery spend") in facts


def test_engine_helpers_and_starter_stubs():
    assert engine.is_variable("?cat") is True
    assert engine.is_variable("Groceries") is False
    assert engine.apply_subst(("spent", "?cat", "?amt"), {"?cat": "Groceries"}) == ("spent", "Groceries", "?amt")
    assert engine.eval_builtin(("gt", "?s", "?lim"), {"?s": 8500, "?lim": 7000}) is True
    assert engine.eval_builtin(("le", "?s", "?lim"), {"?s": 8500, "?lim": 7000}) is False

    kb = load_sample_kb()
    with pytest.raises(NotImplementedError):
        engine.unify("?x", "Groceries", {})
    with pytest.raises(NotImplementedError):
        engine.forward_chain(kb)
    with pytest.raises(NotImplementedError):
        engine.backward_chain(kb, ("over_budget", "Groceries"))


def test_dialogue_follow_up_why_and_out_of_domain(monkeypatch):
    kb = load_sample_kb()
    dm = dialogue.DialogueManager(kb)

    # Out-of-domain never guesses
    ood = dm.reply("Tell me a joke about penguins")
    assert ood["intent"] == "out_of_domain"
    assert "will not make up" in ood["text"]

    # Missing category triggers follow-up question
    ask = dm.reply("Am I over budget?")
    assert ask["intent"] == "follow_up"
    assert "Which category" in ask["text"]

    # Mock backward_chain to verify DialogueManager + Why? integration
    fake_tree = engine.ProofStep(
        goal=("over_budget", "Groceries"),
        rule_name="R1_over_budget",
        subst={"?cat": "Groceries", "?s": 8500.0, "?lim": 7000.0},
        children=[
            engine.ProofStep(goal=("spent", "Groceries", 8500.0), rule_name=None),
            engine.ProofStep(goal=("budget_limit", "Groceries", 7000.0), rule_name=None),
        ],
    )
    monkeypatch.setattr(
        dialogue,
        "backward_chain",
        lambda _kb, _goal: engine.ProofResult(proved=True, solutions=[{}], proof_trees=[fake_tree]),
    )

    ans = dm.reply("Groceries")
    assert ans["proved"] is True
    assert "YES" in ans["text"]

    why = dm.reply("Why?")
    assert why["intent"] == "why"
    assert "R1_over_budget" in why["text"]
    assert "('spent', 'Groceries', 8500.0)" in why["text"]
