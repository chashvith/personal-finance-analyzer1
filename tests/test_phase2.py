import pandas as pd

from app.chat_tools import ChatTools
from phase2 import dialogue, engine
from phase2.intent import IntentRecognizer
from phase2.kb import (
    DOMAIN_RULES,
    KnowledgeBase,
    Rule,
    facts_from_chat_tools,
    load_sample_kb,
)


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


def test_intent_recognizer_handles_spending_too_much_and_peer_comparisons():
    rec = IntentRecognizer()
    result = rec.classify(
        "am i spending too much on groceries",
        known_categories=["Groceries"],
    )
    assert result.intent == "over_budget"
    assert result.slots["category"] == "Groceries"

    misspelled_category = rec.classify(
        "am i spending too much on groeries",
        known_categories=["Groceries"],
    )
    assert misspelled_category.intent == "over_budget"

    peer_comparison = rec.classify(
        "at which places im spending more money than a average person",
        known_categories=["Groceries"],
    )
    assert peer_comparison.intent == "out_of_domain"

    dm = dialogue.DialogueManager(load_sample_kb())
    follow_up = dm.reply("am i spending too much on groeries")
    assert follow_up["intent"] == "follow_up"
    answer = dm.reply("Groceries")
    assert answer["intent"] == "over_budget"
    assert "YES" in answer["text"]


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


def test_unify_and_builtin_helpers():
    assert engine.is_variable("?cat") is True
    assert engine.is_variable("Groceries") is False
    assert engine.apply_subst(("spent", "?cat", "?amt"), {"?cat": "Groceries"}) == ("spent", "Groceries", "?amt")
    assert engine.eval_builtin(("gt", "?s", "?lim"), {"?s": 8500, "?lim": 7000}) is True
    assert engine.eval_builtin(("le", "?s", "?lim"), {"?s": 8500, "?lim": 7000}) is False
    assert engine.eval_builtin(("gt", "?unbound", 5), {}) is None

    original = {"?existing": "Rent"}
    assert engine.unify(
        ("spent", "?cat", "?amount"),
        ("spent", "Groceries", 8500.0),
        original,
    ) == {"?existing": "Rent", "?cat": "Groceries", "?amount": 8500.0}
    assert original == {"?existing": "Rent"}
    assert engine.unify("?x", "Groceries", {"?x": "Rent"}) is None
    assert engine.unify("?x", ("spends", "?x")) is None
    assert engine.unify(("over_budget", "Groceries"), ("over_budget", "Rent")) is None


def test_forward_chaining_iterates_and_records_proofs():
    kb = KnowledgeBase(
        facts=[("seed", "A")],
        rules=[
            Rule("R2", ("result", "?x"), [("intermediate", "?x")]),
            Rule("R1", ("intermediate", "?x"), [("seed", "?x")]),
        ],
    )
    one_pass, one_trace = engine.forward_chain(kb, max_steps=1)
    assert ("intermediate", "A") in one_pass
    assert ("result", "A") not in one_pass
    assert [step.rule_name for step in one_trace] == ["R1"]

    facts, trace = engine.forward_chain(kb)
    assert ("result", "A") in facts
    assert [step.rule_name for step in trace] == ["R1", "R2"]
    assert trace[-1].children[0].rule_name == "R1"


def test_chaining_defers_unbound_builtins_and_keeps_rule_variables_apart():
    kb = KnowledgeBase(
        facts=[("number", "A", 7), ("number", "B", 3)],
        rules=[
            Rule(
                "R_threshold",
                ("passes", "?item"),
                [("gt", "?value", 5), ("number", "?item", "?value")],
            )
        ],
    )
    assert ("passes", "A") in engine.forward_chain(kb)[0]
    assert ("passes", "B") not in engine.forward_chain(kb)[0]
    result = engine.backward_chain(kb, ("passes", "?item"))
    assert result.proved is True
    assert result.solutions[0]["?item"] == "A"
    assert result.proof_trees[0].children[-1].detail == "builtin"

    family = KnowledgeBase(
        facts=[("parent", "A", "B"), ("parent", "B", "C")],
        rules=[
            Rule("R_parent_is_ancestor", ("ancestor", "?x", "?y"), [("parent", "?x", "?y")]),
            Rule(
                "R_transitive_ancestor",
                ("ancestor", "?x", "?y"),
                [("parent", "?x", "?middle"), ("ancestor", "?middle", "?y")],
            ),
        ],
    )
    result = engine.backward_chain(family, ("ancestor", "A", "?descendant"))
    assert result.proved is True
    assert {solution["?descendant"] for solution in result.solutions} == {"B", "C"}
    assert not engine.backward_chain(
        family, ("ancestor", "A", "?descendant"), depth=3, max_depth=2
    ).proved

    cyclic = KnowledgeBase(
        rules=[Rule("R_loop", ("loop", "?x"), [("loop", "?x")])]
    )
    assert not engine.backward_chain(cyclic, ("loop", "A"), max_depth=3).proved


def test_sample_kb_rules_and_domain_rule_count():
    assert len(DOMAIN_RULES) >= 15
    assert len({rule.name for rule in DOMAIN_RULES}) == len(DOMAIN_RULES)
    facts, _ = engine.forward_chain(load_sample_kb())
    assert ("over_budget", "Groceries") in facts
    assert ("healthy_savings", "2026-02") in facts
    assert ("active_subscription", "NETFLIX") in facts

    proof = engine.backward_chain(load_sample_kb(), ("over_budget", "Groceries"))
    assert proof.proved is True
    assert proof.proof_trees[0].rule_name == "R1_over_budget"
    assert [child.detail for child in proof.proof_trees[0].children] == ["fact", "fact", "builtin"]


def test_domain_rules_derive_finance_review_cues():
    kb = KnowledgeBase(
        facts=[
            ("spent", "Groceries", 12000.0),
            ("tx_count", "Groceries", 12),
            ("budget_limit", "Groceries", 10000.0),
            ("monthly_income", "2026-02", 15000.0),
            ("monthly_spend", "2026-02", 55000.0),
            ("savings_rate", "2026-02", 0.05),
            ("subscription_monthly_cost", "SPOTIFY", 2500.0),
            ("recurring_count", "NETFLIX", 7),
            ("flagged_anomaly", "UPI/SHOP", 6000.0, "duplicate"),
            ("forecast_spend", "Groceries", 13000.0),
        ],
        rules=load_sample_kb().rules,
    )
    facts, _ = engine.forward_chain(kb)
    derived = set(facts)
    assert {
        ("high_category_spend", "Groceries"),
        ("frequent_category_activity", "Groceries"),
        ("high_value_anomaly", "UPI/SHOP", 6000.0),
        ("low_income_month", "2026-02"),
        ("high_spending_month", "2026-02"),
        ("low_savings_rate", "2026-02"),
        ("costly_subscription", "SPOTIFY"),
        ("forecast_increase", "Groceries"),
        ("high_activity_over_budget", "Groceries"),
        ("financial_caution", "2026-02"),
        ("high_spend_frequent_category", "Groceries"),
        ("established_recurring_payment", "NETFLIX"),
    } <= derived


def test_dialogue_follow_up_why_and_out_of_domain():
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

    ans = dm.reply("Groceries")
    assert ans["proved"] is True
    assert "YES" in ans["text"]

    why = dm.reply("Why?")
    assert why["intent"] == "why"
    assert "R1_over_budget" in why["text"]
    assert "('spent', 'Groceries', 8500.0)" in why["text"]

    privacy = dm.reply("Is my data private and safe?")
    assert privacy["intent"] == "app_faq"
    assert "No transaction data or prompts leave your device" in privacy["text"]
