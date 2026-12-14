"""10-Query Test Runner for Phase 2 (and optional comparison with Phase 1).

Run with:
    python3 -m phase2.run_queries
"""
from __future__ import annotations

import time
from pathlib import Path

from phase2.dialogue import DialogueManager
from phase2.kb import build_kb_from_csv, load_sample_kb

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = ROOT / "data" / "synthetic_labeled.csv"

DEFAULT_BUDGETS = {
    "Groceries": 7000.0,
    "Dining Out": 3500.0,
    "Food Delivery": 2500.0,
    "Rent": 18000.0,
    "Transport": 3000.0,
    "Shopping": 4000.0,
}

# Suggested 10 queries covering Section 8 item 5 categories:
# simple facts, rule-based queries, paraphrases, missing info, and out-of-domain.
SUGGESTED_QUERIES: list[tuple[str, str]] = [
    ("Simple fact", "How much did I spend on Groceries?"),
    ("Rule (YES)", "Am I over budget on Groceries?"),
    ("Paraphrase of #2", "Did my Groceries expenses exceed the limit?"),
    ("Rule (NO / check)", "Am I within budget on Groceries?"),
    ("Rule (Savings)", "Is my savings rate healthy?"),
    ("Rule (Subscriptions)", "Is NETFLIX an active subscription?"),
    ("Missing info (follow-up)", "Am I over budget?"),
    ("Explainability", "Why?"),
    ("App FAQ (offline)", "Is my data private and safe?"),
    ("Out of domain", "Who won the cricket world cup in 2011?"),
]


def main() -> None:
    if SAMPLE_CSV.exists():
        kb, _ = build_kb_from_csv(SAMPLE_CSV, budgets=DEFAULT_BUDGETS)
        src = str(SAMPLE_CSV.name)
    else:
        kb = load_sample_kb()
        src = "SAMPLE_FACTS"

    dm = DialogueManager(kb)
    print(f"=== Running {len(SUGGESTED_QUERIES)} Test Queries on Phase 2 ({src}) ===\n")

    timings: list[float] = []
    for idx, (kind, query) in enumerate(SUGGESTED_QUERIES, 1):
        t0 = time.perf_counter()
        out = dm.reply(query)
        dt = time.perf_counter() - t0
        timings.append(dt)
        print(f"[{idx:02d}] ({kind}) Q: {query}")
        print(f"     Intent: {out['intent']} | Time: {dt * 1000:.2f} ms")
        print(f"     Answer: {out['text']}\n")
        # If the bot asked a follow-up question, simulate the user answering the missing slot
        if out["intent"] == "follow_up":
            follow = "Groceries"
            t1 = time.perf_counter()
            out2 = dm.reply(follow)
            dt2 = time.perf_counter() - t1
            print(f"     Follow-up User: {follow} -> [{out2['intent']}] ({dt2 * 1000:.2f} ms)")
            print(f"     Answer: {out2['text']}\n")

    avg_ms = (sum(timings) / len(timings)) * 1000 if timings else 0.0
    print(f"Average response time: {avg_ms:.2f} ms ({avg_ms / 1000:.4f} s)")


if __name__ == "__main__":
    main()
